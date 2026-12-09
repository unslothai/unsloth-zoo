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

"""Compile qualification, policy resolution, and runtime monkey patches for MLX.

Canonical compile entrypoint for Unsloth's MLX training stack. Owns three
layers: qualification (scan installed `mlx_vlm` architectures for compile
blockers), policy (decide compile / eager / raise per run), and runtime
patching (install monkey patches so verified architectures compile without
per-architecture shims). Qualification is conservative: architectures are
compile-ready only once explicitly verified.
"""

from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_right
from functools import lru_cache, partial, wraps
from pathlib import Path
from itertools import accumulate
import ast
import importlib
import inspect
import mlx.core as mx
import numpy as np
import pkgutil
import re
import sys
import textwrap
from typing import Any, Callable, Iterable, Mapping


_PATCHES_INSTALLED = False
_PATCHED_ARCHES: set[str] = set()
# Installed embedders that encode the images and videos of one batch (`_encode_media_streams`); families that
# inherit one (Qwen4, Prism) encode both too.
_MIXED_MEDIA_EMBEDDERS: set = set()
_PATCHED_PATTERN_BUNDLES: set[str] = set()
_PATCH_BINDINGS: set[tuple[str, str, str, str]] = set()

# Whether the Qwen3-VL vision norm patch casts the fp32 norm output back to the activation dtype; mirrors
# MLXTrainingConfig cast_norm_output_to_input_dtype, flipped by the trainer's _set_norm_output_cast_to_input_dtype so
# both paths agree.
_QWEN3_VISION_NORM_CAST_OUTPUT = True
_QWEN3_VISUAL_STATE_KEY = "_unsloth_qwen3_visual_state"
_QWEN3_VISUAL_POSITIONS_KEY = "_unsloth_qwen3_visual_positions"
_QWEN3_VISUAL_WIDTH_KEY = "_unsloth_qwen3_visual_width"


def set_qwen3_vision_norm_cast_output(enabled: bool) -> None:
    global _QWEN3_VISION_NORM_CAST_OUTPUT
    _QWEN3_VISION_NORM_CAST_OUTPUT = bool(enabled)

# mlx compile verified: qwen2_5_vl real training; gemma4_unified real training; gemma3, qwen3_vl, qwen3_5, qwen3_5_moe,
# gemma4, paligemma, moondream3 synthetic only; SmolVLM patched, unqualified until a real run passes (mlx-vlm hits MLX
# primitive-less-array failures after compiled calls).
_VERIFIED_TRAINING_ARCHES: set[str] = {
    "aya_vision",
    "deepseekocr",
    "deepseekocr_2",
    "gemma3",
    "gemma3n",
    "gemma4",
    "gemma4_unified",
    # Nested `text_config` decoder must qualify too, else gemma4 stays eager.
    "gemma4_text",
    "dots_ocr",
    "ernie4_5_moe_vl",
    "glm4v",
    # glm4v_moe stays eager: MLX 0.32 raises IndexError (_Map_base::at) compiling its decoder, which re-sections one
    # cos/sin array per layer; the fallback misses it.
    "glm5_next",
    "glm_ocr",
    "idefics2",
    "idefics3",
    "kimi_vl",
    "llama4",
    "llava",
    "llava_bunny",
    "llava_next",
    "mage_vl",
    "kimi_k3",
    # kimi_k3's nested decoder, which has to be qualified for its parent to be.
    "kimi_linear",
    "minimax_m3_vl",
    "muse_glimmer",
    "mistral3",
    "mistral4",
    "moondream2",
    "mllama",
    "moondream3",
    "multi_modality",
    "paddleocr_vl",
    "paligemma",
    "phi4_siglip",
    "phi4mm",
    "phi3_v",
    "pixtral",
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3",
    "qwen3_5",
    "qwen3_5_moe",
    # mlx-vlm 0.7.4+ names these as qwen3_5 / qwen3_5_moe's `text_config` decoders.
    "qwen3_5_moe_text",
    "qwen3_5_text",
    "qwen3_omni_moe",
    "qwen3_vl_moe",
    "qwen3_vl",
    "qwen4_exp",
    "qwen4",
    "qwen4_text",
    "qwen4_moe_text",
    # Ternary Bonsai 2: Qwen3.5's Model with Hadamard-packed linears swapped in.
    "prism_hadamard_qwen35",
}
_VERIFIED_GENERATION_ARCHES: set[str] = set()

_MODEL_REPO_TRAINING_COMPILE_BLOCKLIST: tuple[tuple[str, str], ...] = (
    (
        "smolvlm",
        "SmolVLM/Idefics3 real training currently leaves MLX primitive-less arrays after compiled execution",
    ),
)

# Compiled training is qualified on the CCE loss only: use_cce=False runs the upstream Model.__call__, which still reads these values on the host.
_CCE_ONLY_TRAINING_COMPILE_ARCHES: dict[str, str] = {
    "ernie4_5_moe_vl": "its token types and rotary positions",
}


_BACKEND_CONFIG_KEYS = (
    "text_config",
    "language_config",
    "llm_config",
)

_BLOCKER_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "data_to_python": (
        re.compile(r"\.item\s*\("),
        re.compile(r"\.tolist\s*\("),
        re.compile(r"np\.where\s*\("),
        re.compile(r"mx\.eval\s*\("),
    ),
    "ragged_python_control_flow": (
        re.compile(r"mx\.split\([^)]*tolist\s*\("),
        re.compile(r"\.append\s*\("),
        re.compile(r"for\s+\w+\s+in\s+enumerate\s*\("),
        re.compile(r"for\s+\w+\s+in\s+range\s*\("),
        re.compile(r"\bwhile\b"),
    ),
    "mutable_model_state": (
        re.compile(r"_position_ids"),
        re.compile(r"_rope_deltas"),
        re.compile(r"\.pop\s*\("),
    ),
}

_TRAIT_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "qwen_like_image_merge": (
        re.compile(r"merge_input_ids_with_image_features"),
        re.compile(r"image_token_(?:id|index)"),
    ),
    "qwen2_vision_windowing": (
        re.compile(r"VisionRotaryEmbedding"),
        re.compile(r"get_window_index"),
        re.compile(r"rot_pos_emb"),
    ),
    "qwen3_deepstack_multimodal": (
        re.compile(r"_deepstack_process"),
        re.compile(r"visual_pos_masks"),
        re.compile(r"fast_pos_embed_interpolate"),
    ),
    "single_image_token_merge": (
        re.compile(r"_prepare_inputs_for_multimodal"),
        re.compile(r"merge_input_ids_with_image_features"),
    ),
    "mistral4_attention_backend": (
        re.compile(r"Mistral4Attention"),
        re.compile(r"qk_rope_head_dim"),
    ),
    "gemma3n_multiscale_fusion": (
        re.compile(r"MobileNetV5MultiScaleFusionAdapter"),
        re.compile(r"merge_multimodal_and_text"),
    ),
    "deepseek_ocr_multimodal": (
        re.compile(r"get_abs_pos_sam"),
        re.compile(r"MlpProjector"),
        re.compile(r"sam_config"),
    ),
    "masked_scatter_multimodal": (
        re.compile(r"def masked_scatter"),
        re.compile(r"special_image_mask"),
        re.compile(r"image_mask_expanded"),
    ),
    "padded_image_filtering": (
        re.compile(r"pixel_attention_mask"),
        re.compile(r"real_images_inds"),
        re.compile(r"patch_attention_mask"),
    ),
    "negative_image_placeholders": (
        re.compile(r"inputs\s*<\s*0"),
        re.compile(r"vision_embed_tokens"),
        re.compile(r"image_sizes"),
    ),
    "expanded_image_placeholders": (
        re.compile(r"add_image_token"),
        re.compile(r"num_image_tokens"),
        re.compile(r"image_token_index"),
    ),
    "phi4_multimodal_spans": (
        re.compile(r"pixel_attention_mask"),
        re.compile(r"spatial_shapes"),
        re.compile(r"audio_token_index|IMAGE_TOKEN_INDEX"),
    ),
    "cross_attention_kv": (
        re.compile(r"cross_attention_states"),
        re.compile(r"cross_attention_mask"),
    ),
    "mutable_position_state": (
        re.compile(r"_position_ids"),
        re.compile(r"_rope_deltas"),
    ),
}

_TRAINING_VERIFIER_HINTS: dict[str, str] = {
    "aya_vision": "verify_aya_vision",
    "deepseekocr": "verify_deepseekocr",
    "deepseekocr_2": "verify_deepseekocr2",
    "gemma3": "verify_gemma3",
    "gemma3n": "verify_gemma3n",
    "gemma4": "verify_gemma4",
    "gemma4_unified": "verify_gemma4_unified",
    "gemma4_text": "verify_gemma4_text",
    "dots_ocr": "verify_dots_ocr",
    "ernie4_5_moe_vl": "verify_ernie4_5_moe_vl",
    "glm4v": "verify_glm4v",
    "glm5_next": "verify_glm5_next",
    "glm_ocr": "verify_glm_ocr",
    "idefics2": "verify_idefics2",
    "idefics3": "verify_idefics3",
    "kimi_vl": "verify_kimi_vl",
    "llama4": "verify_llama4",
    "llava": "verify_llava",
    "llava_bunny": "verify_llava_bunny",
    "llava_next": "verify_llava_next",
    "mage_vl": "verify_mage_vl",
    "kimi_k3": "verify_kimi_k3",
    "kimi_linear": "verify_kimi_linear",
    "minimax_m3_vl": "verify_minimax_m3_vl",
    "muse_glimmer": "verify_muse_glimmer",
    "mistral3": "verify_mistral3",
    "mistral4": "verify_mistral4",
    "moondream2": "verify_moondream2",
    "mllama": "verify_mllama",
    "moondream3": "verify_moondream3",
    "multi_modality": "verify_multi_modality",
    "paddleocr_vl": "verify_paddleocr_vl",
    "paligemma": "verify_paligemma",
    "phi4_siglip": "verify_phi4_siglip",
    "phi4mm": "verify_phi4mm",
    "phi3_v": "verify_phi3_v",
    "pixtral": "verify_pixtral",
    "qwen2_vl": "verify_qwen2_vl",
    "qwen2_5_vl": "verify_qwen2_5_vl",
    "qwen3": "verify_qwen3",
    "qwen3_5": "verify_qwen3_5",
    "qwen3_5_moe": "verify_qwen3_5_moe",
    "qwen3_5_moe_text": "verify_qwen3_5_moe_text",
    "qwen3_5_text": "verify_qwen3_5_text",
    "qwen3_omni_moe": "verify_qwen3_omni_moe",
    "qwen3_vl_moe": "verify_qwen3_vl_moe",
    "qwen3_vl": "verify_qwen3_vl",
    "qwen4_exp": "verify_qwen4_exp",
    "qwen4": "verify_qwen4",
    "qwen4_text": "verify_qwen4_text",
    "qwen4_moe_text": "verify_qwen4_moe_text",
    "smolvlm": "verify_smolvlm",
}


@dataclass(frozen=True)
class MLXVLMTraitReport:
    """Static scan result for one installed `mlx_vlm` architecture; architecture-level hints only (blocker categories, shared patch bundles, qualification state)."""

    arch: str
    blocker_categories: tuple[str, ...]
    pattern_traits: tuple[str, ...]
    backend_arches: tuple[str, ...]
    verification_state: str
    verifier_hint: str | None = None


@dataclass(frozen=True)
class CompilePatternBundle:
    """Reusable compile patch bundle keyed by architecture traits: declares its matcher, semantic primitives, family
    adapter and runtime primitives; installed by a generic patch-plan executor, not per-architecture dispatch."""

    name: str
    description: str
    matcher: Callable[[str, MLXVLMTraitReport], bool]
    primitive_names: tuple[str, ...] = ()
    adapter_name: str | None = None
    protocol_names: tuple[str, ...] = ()
    runtime_primitive_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class MLXVLMCompilePolicy:
    """User-facing compile policy after CLI/config normalization."""

    mode: str = "best_effort"
    arch_overrides: tuple[tuple[str, str], ...] = ()
    backend_overrides: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ResolvedTrainingCompileDecision:
    """Final per-model compile decision used by the trainer."""

    arch: str
    enabled: bool
    policy_mode: str
    fallback_allowed: bool
    strict_requested: bool
    should_raise: bool
    reason: str
    qualification: "MLXVLMCompileQualification | None"
    backend_qualifications: tuple["MLXVLMCompileQualification", ...] = ()
    support_state: str = "unsupported"
    setting_recommendations: tuple["CompileSettingRecommendation", ...] = ()
    patch_mode: str = "patched"


@dataclass(frozen=True)
class MLXVLMCompileQualification:
    """Qualified compile status for one architecture after patches are installed."""

    arch: str
    training_compile: bool
    generation_compile: bool
    patched: bool
    blocker_categories: tuple[str, ...]
    reason: str
    verification_state: str = "unqualified"
    support_state: str = "unsupported"
    backend_arches: tuple[str, ...] = ()
    installed_patterns: tuple[str, ...] = ()
    trait_report: MLXVLMTraitReport | None = None


@dataclass(frozen=True)
class CompilePatchPrimitive:
    """Reusable compile-safe operation shared across multiple model families."""

    name: str
    description: str


@dataclass(frozen=True)
class CompilePatchAdapter:
    """Thin family-level contract for shared patch primitives; prefer semantic matching (source traits or naming) over
    explicit architecture lists so new families pick up existing adapters."""

    name: str
    description: str
    arch_names: tuple[str, ...] = ()
    arch_prefixes: tuple[str, ...] = ()
    required_traits: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompilePatchPlan:
    """Resolved patch plan that bridges the declarative bundle registry and the monkey patches applied at runtime."""

    bundle_name: str
    adapter_name: str | None
    protocol_names: tuple[str, ...]
    semantic_primitives: tuple[str, ...]
    runtime_primitives: tuple[str, ...]


@dataclass(frozen=True)
class CompileSettingRecommendation:
    """Recommended or auto-applied training setting for compile stability."""

    setting: str
    recommended_value: object
    reason: str
    auto_applied: bool = False


@dataclass(frozen=True)
class CompileTraceReport:
    """Machine-readable explanation of compile support for one model or arch."""

    arch: str
    patch_mode: str
    backend_arches: tuple[str, ...]
    verification_state: str
    support_state: str
    blocker_categories: tuple[str, ...]
    pattern_traits: tuple[str, ...]
    matched_bundles: tuple[str, ...]
    installed_bundles: tuple[str, ...]
    patch_primitives: tuple[str, ...]
    runtime_primitives: tuple[str, ...]
    adapters: tuple[str, ...]
    qualification_reason: str
    decision_mode: str
    decision_enabled: bool
    decision_reason: str
    fallback_allowed: bool
    strict_requested: bool
    backend_qualification_arches: tuple[str, ...] = ()
    recommendations: tuple[CompileSettingRecommendation, ...] = ()
    direct_protocols: tuple[str, ...] = ()
    inferred_protocols: tuple[str, ...] = ()
    satisfied_protocols: tuple[str, ...] = ()
    missing_protocols: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompileProtocolRequirement:
    """Patchable runtime protocol used to discover generic MLX patch targets."""

    name: str
    description: str
    candidate_method_names: tuple[str, ...]
    module_keywords: tuple[str, ...] = ()
    source_tokens: tuple[str, ...] = ()
    required_traits: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompileProtocolTarget:
    """One discovered runtime target that may satisfy a compile patch protocol."""

    protocol_name: str
    arch: str
    module_name: str
    class_name: str
    method_name: str
    matched_traits: tuple[str, ...]
    missing_source_tokens: tuple[str, ...] = ()
    status: str = "protocol_matched"
    signature: str | None = None


@dataclass(frozen=True)
class CompilePatchabilityReport:
    """Maintainer-facing dry-run report for compile patch support on one arch."""

    arch: str
    support_state: str
    matched_bundles: tuple[str, ...]
    suggested_patch_plan: tuple[CompilePatchPlan, ...]
    discovered_targets: tuple[CompileProtocolTarget, ...]
    direct_protocols: tuple[str, ...]
    inferred_protocols: tuple[str, ...]
    satisfied_protocols: tuple[str, ...]
    missing_protocols: tuple[str, ...]
    blockers: tuple[str, ...]


@lru_cache(maxsize=1)
def _iter_arch_modules() -> Iterable[tuple[str, Path]]:
    """Yield installed `mlx_vlm.models.<arch>` package roots, inspecting the installed package rather than a static registry so qualification matches the venv."""

    try:
        import mlx_vlm.models as vlm_models_pkg
    except ImportError:
        return ()

    roots = []
    for module_path in vlm_models_pkg.__path__:
        root = Path(module_path)
        if root.exists():
            roots.append(root)

    items = []
    seen = set()
    for root in roots:
        for _, modname, ispkg in pkgutil.iter_modules([str(root)]):
            if not ispkg or modname.startswith("__") or modname in seen:
                continue
            seen.add(modname)
            items.append((modname, root / modname))
    return tuple(sorted(items, key=lambda x: x[0]))


@lru_cache(maxsize=1)
def discover_architectures() -> tuple[str, ...]:
    """Return discovered `mlx_vlm` architecture names from the active env."""

    return tuple(name for name, _ in _iter_arch_modules())


@lru_cache(maxsize=None)
def _read_architecture_source(arch: str) -> str:
    """Read non-processor Python source for one installed architecture."""

    arch_dir = dict(_iter_arch_modules()).get(arch)
    if arch_dir is None or not arch_dir.exists():
        return ""

    chunks = []
    for path in arch_dir.rglob("*.py"):
        if path.name.startswith("processing") or "__pycache__" in path.parts:
            continue
        try:
            chunks.append(path.read_text(encoding="utf-8"))
        except OSError:
            continue
    return "\n\n".join(chunks)


def _scan_architecture_sources(arch: str) -> tuple[str, ...]:
    """Scan architecture source for coarse compile blocker categories."""

    source = _read_architecture_source(arch)
    if not source:
        return ()
    categories = set()
    for category, patterns in _BLOCKER_PATTERNS.items():
        if any(pattern.search(source) for pattern in patterns):
            categories.add(category)
    return tuple(sorted(categories))


def _scan_pattern_traits(arch: str) -> tuple[str, ...]:
    """Scan architecture source for reusable patch traits."""

    source = _read_architecture_source(arch)
    if not source:
        return ()
    traits = set()
    for trait, patterns in _TRAIT_PATTERNS.items():
        if any(pattern.search(source) for pattern in patterns):
            traits.add(trait)
    return tuple(sorted(traits))


def _verification_state(
    arch: str,
    patched: bool,
    has_pattern_candidates: bool,
) -> str:
    """Classify verification state for reporting and policy explanations."""

    if arch in _VERIFIED_TRAINING_ARCHES and arch in _VERIFIED_GENERATION_ARCHES:
        return "fully_verified"
    if arch in _VERIFIED_TRAINING_ARCHES:
        return "training_verified"
    if arch in _VERIFIED_GENERATION_ARCHES:
        return "generation_verified"
    if patched:
        return "patched_unverified"
    if has_pattern_candidates:
        return "pattern_candidate"
    return "unqualified"


def _support_state(
    *,
    training_ok: bool,
    generation_ok: bool,
    patched: bool,
    matched_patterns: tuple[str, ...] = (),
) -> str:
    """User-facing support state for one architecture; `supported_inferred` means patterns matched but the family is not
    explicitly verified, so runtime policy stays conservative."""

    if training_ok or generation_ok:
        return "supported_verified"
    if patched and matched_patterns:
        return "supported_inferred"
    if patched:
        return "patched_unverified"
    if matched_patterns:
        return "fallback_only"
    return "unsupported"


@lru_cache(maxsize=1)
def list_compile_patch_primitives() -> tuple[CompilePatchPrimitive, ...]:
    """Return the reusable compile-safe primitive registry."""

    return (
        CompilePatchPrimitive(
            name="safe_fused_sdpa_mask",
            description="Protect MLX fused SDPA from NaN gradients on fully masked additive float rows.",
        ),
        CompilePatchPrimitive(
            name="compile_safe_feature_merge",
            description="Merge placeholder-token multimodal features without NumPy or mutation-heavy scatter.",
        ),
        CompilePatchPrimitive(
            name="compile_safe_masked_scatter",
            description="Flatten masked-scatter style image/audio insertion into pure MLX array ops.",
        ),
        CompilePatchPrimitive(
            name="segmented_vision_attention",
            description="Split vision q/k/v by cumulative sequence lengths and run fused SDPA per chunk.",
        ),
        CompilePatchPrimitive(
            name="vision_metadata_normalization",
            description="Normalize tiny grid/shape/span metadata to immutable Python tuples before compiled array math.",
        ),
        CompilePatchPrimitive(
            name="explicit_position_plumbing",
            description="Replace mutable or host-side position state with explicit position-id handling.",
        ),
        CompilePatchPrimitive(
            name="cached_image_feature_plumbing",
            description="Support cached image feature injection through get_input_embeddings paths.",
        ),
        CompilePatchPrimitive(
            name="dtype_normalization",
            description="Cast pixels, masks, and multimodal features to stable dtypes for compiled training.",
        ),
        CompilePatchPrimitive(
            name="padded_image_filtering",
            description="Replace Python-side padded image filtering with compile-safe MLX operations.",
        ),
        CompilePatchPrimitive(
            name="static_shape_feature_compaction",
            description="Reorder padded multimodal features instead of compacting them, so the shape stops depending on mask contents.",
        ),
        CompilePatchPrimitive(
            name="training_prefill_mode_bypass",
            description="Skip generation-only chunked-prefill bookkeeping while training, where it costs host syncs and mutable state but nothing reads it.",
        ),
        CompilePatchPrimitive(
            name="device_sharded_gather",
            description="Gather from a row-sharded table on device, masked per shard, instead of picking shards from host-read ids.",
        ),
        CompilePatchPrimitive(
            name="presence_check_bypass",
            description="Drop a host check for whether a token kind is present when its answer cannot change the result.",
        ),
    )


@lru_cache(maxsize=1)
def list_protocol_requirements(
    protocol_name: str | None = None,
) -> tuple[CompileProtocolRequirement, ...]:
    """Protocol registry for generic compile target discovery; protocols are the stable runtime contracts checked when reusing a patch primitive for a new family."""

    protocols = (
        CompileProtocolRequirement(
            name="multimodal_merge",
            description="Model-level multimodal embedding merge path.",
            candidate_method_names=(
                "get_input_embeddings",
                "merge_input_ids_with_image_features",
                "_merge_input_ids_with_image_features",
                "_prepare_inputs_for_multimodal",
            ),
            source_tokens=("input_ids", "image", "embed"),
            required_traits=(
                "qwen_like_image_merge",
                "single_image_token_merge",
                "deepseek_ocr_multimodal",
                "negative_image_placeholders",
                "expanded_image_placeholders",
                "phi4_multimodal_spans",
            ),
        ),
        CompileProtocolRequirement(
            name="vision_attention",
            description="Vision attention implementation that can be chunked or mask-normalized.",
            candidate_method_names=("__call__",),
            module_keywords=("vision",),
            source_tokens=("qkv", "scale"),
            required_traits=(
                "qwen2_vision_windowing",
                "qwen3_deepstack_multimodal",
                "mistral4_attention_backend",
                "deepseek_ocr_multimodal",
            ),
        ),
        CompileProtocolRequirement(
            name="position_primitives",
            description="Vision or language position helper path requiring compile-safe metadata handling.",
            candidate_method_names=(
                "rot_pos_emb",
                "get_window_index",
                "fast_pos_embed_interpolate",
                "get_rope_index",
            ),
            source_tokens=("pos",),
            required_traits=(
                "qwen2_vision_windowing",
                "qwen3_deepstack_multimodal",
                "mutable_position_state",
            ),
        ),
        CompileProtocolRequirement(
            name="cached_image_features",
            description="Embedding path that accepts cached or precomputed visual features.",
            candidate_method_names=("get_input_embeddings", "_prepare_inputs_for_multimodal"),
            source_tokens=("cached", "image"),
            required_traits=(
                "qwen2_vision_windowing",
                "qwen3_deepstack_multimodal",
                "single_image_token_merge",
                "padded_image_filtering",
                "deepseek_ocr_multimodal",
                "negative_image_placeholders",
                "expanded_image_placeholders",
                "phi4_multimodal_spans",
            ),
        ),
        CompileProtocolRequirement(
            name="masked_scatter",
            description="Masked-scatter or placeholder insertion helper for multimodal features.",
            candidate_method_names=("masked_scatter", "merge_multimodal_and_text"),
            source_tokens=("mask",),
            required_traits=("masked_scatter_multimodal", "gemma3n_multiscale_fusion"),
        ),
        CompileProtocolRequirement(
            name="placeholder_expansion",
            description="Families that expand or replace negative/repeated placeholder spans.",
            candidate_method_names=(
                "_prepare_inputs_for_multimodal",
                "get_input_embeddings",
                "merge_input_ids_with_image_features",
            ),
            source_tokens=("token", "image"),
            required_traits=(
                "negative_image_placeholders",
                "expanded_image_placeholders",
                "phi4_multimodal_spans",
            ),
        ),
        CompileProtocolRequirement(
            name="padded_image_filtering",
            description="Python-side padded image filtering path that should become pure MLX ops.",
            candidate_method_names=("_prepare_inputs_for_multimodal", "get_input_embeddings"),
            source_tokens=("pixel_attention_mask", "real_images_inds"),
            required_traits=("padded_image_filtering",),
        ),
        CompileProtocolRequirement(
            name="deepstack_process",
            description="Visual deepstack side-channel that injects extra visual embeddings into the language path.",
            candidate_method_names=("_deepstack_process",),
            source_tokens=("visual", "embed"),
            required_traits=("qwen3_deepstack_multimodal",),
        ),
    )
    if protocol_name is None:
        return protocols
    return tuple(proto for proto in protocols if proto.name == protocol_name)


@lru_cache(maxsize=1)
def list_compile_patch_adapters() -> tuple[CompilePatchAdapter, ...]:
    """Return family-level adapters used by the compile patch registry."""

    return (
        CompilePatchAdapter(
            name="qwen_like_merge",
            description="Families that merge one placeholder token per image or video feature segment.",
            arch_names=("glm_ocr", "paddleocr_vl"),
            arch_prefixes=("qwen",),
            required_traits=("qwen_like_image_merge",),
        ),
        CompilePatchAdapter(
            name="qwen3_deepstack",
            description="Qwen3 multimodal families that return visual masks and deepstack embeddings.",
            arch_prefixes=("qwen3",),
            required_traits=("qwen3_deepstack_multimodal",),
        ),
        CompilePatchAdapter(
            name="single_image_token",
            description="Wrappers that merge image features through a single placeholder token path.",
            arch_prefixes=("aya", "llama", "llava", "mistral", "pixtral"),
            required_traits=("single_image_token_merge",),
        ),
        CompilePatchAdapter(
            name="idefics_family",
            description="Idefics-style padded-image families with shared multimodal filtering and embedding contracts.",
            arch_prefixes=("idefics", "smolvlm"),
            required_traits=("padded_image_filtering",),
        ),
        CompilePatchAdapter(
            name="phi_placeholder_family",
            description="Families that encode images or audio via placeholder spans in the text stream.",
            arch_names=("multi_modality",),
            arch_prefixes=("phi",),
            required_traits=(
                "negative_image_placeholders",
                "expanded_image_placeholders",
                "phi4_multimodal_spans",
            ),
        ),
        CompilePatchAdapter(
            name="gemma_vision_family",
            description="Gemma multimodal families with masked-scatter or multiscale fusion style image insertion.",
            arch_prefixes=("gemma",),
            required_traits=("masked_scatter_multimodal", "gemma3n_multiscale_fusion"),
        ),
        CompilePatchAdapter(
            name="ocr_projector_family",
            description="OCR-oriented vision/projector families with custom image sequence construction.",
            arch_names=("glm_ocr", "paddleocr_vl"),
            arch_prefixes=("deepseekocr",),
            required_traits=("deepseek_ocr_multimodal",),
        ),
        CompilePatchAdapter(
            name="mistral_attention_family",
            description="Mistral-family backends that need attention or multimodal wrapper compatibility patches.",
            arch_names=("mistral3", "mistral4", "pixtral", "mllama"),
            required_traits=("mistral4_attention_backend",),
        ),
    )


def normalize_mlx_patch_mode(value) -> str:
    """Normalize compile patch mode for loader, trainer, and test harnesses."""

    mode = str(value or "patched").strip().lower()
    if mode not in {"patched", "unpatched"}:
        raise ValueError(
            "Unsloth: patch_mode must be 'patched' or 'unpatched', "
            f"got {value!r}."
        )
    return mode


def _config_get(config, key, default=None):
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _iter_backend_subconfigs(config) -> Iterable[tuple[str, object]]:
    """Yield likely nested backend configs: the explicit `*_config` allowlist, then visible attributes or mapping keys
    with a `model_type` to catch newer mlx-vlm families."""

    if config is None:
        return ()

    seen = set()
    items = []

    def add(name, value) -> None:
        if value is None or name in seen:
            return
        model_type = _config_get(value, "model_type")
        if not model_type:
            return
        seen.add(name)
        items.append((name, value))

    for key in _BACKEND_CONFIG_KEYS:
        add(key, _config_get(config, key))

    if isinstance(config, Mapping):
        for key, value in config.items():
            if isinstance(key, str) and key.endswith("_config"):
                add(key, value)
    else:
        for key in dir(config):
            if key.startswith("_") or not key.endswith("_config"):
                continue
            try:
                value = getattr(config, key)
            except Exception:
                continue
            add(key, value)

    return tuple(items)


def _extract_backend_arches(config, arch: str | None = None) -> tuple[str, ...]:
    """Extract nested backend model types from an MLX config object."""

    backend_arches = []
    seen = set()
    for key, subconfig in _iter_backend_subconfigs(config):
        model_type = _config_get(subconfig, "model_type")
        if not model_type or model_type == arch or model_type in seen:
            continue
        seen.add(model_type)
        backend_arches.append(model_type)
    return tuple(backend_arches)


def _get_model_config(model):
    return getattr(model, "_config", None) or getattr(model, "config", None)


def get_backend_architectures(model_or_arch) -> tuple[str, ...]:
    """Return nested backend architectures for a loaded MLX model instance."""

    if isinstance(model_or_arch, str):
        return ()

    arch = get_model_architecture(model_or_arch)
    config = _get_model_config(model_or_arch)
    return _extract_backend_arches(config, arch=arch)


def _build_trait_report(
    arch: str,
    backend_arches: tuple[str, ...] = (),
) -> MLXVLMTraitReport:
    """Build one trait report from static source scans and runtime patch state."""

    blockers = _scan_architecture_sources(arch)
    traits = _scan_pattern_traits(arch)
    patched = arch in _PATCHED_ARCHES
    return MLXVLMTraitReport(
        arch=arch,
        blocker_categories=blockers,
        pattern_traits=traits,
        backend_arches=backend_arches,
        verification_state=_verification_state(
            arch,
            patched=patched,
            has_pattern_candidates=bool(traits),
        ),
        verifier_hint=_TRAINING_VERIFIER_HINTS.get(arch),
    )


@lru_cache(maxsize=1)
def build_compile_trait_reports() -> dict[str, MLXVLMTraitReport]:
    """Build trait reports for every discovered architecture in the venv."""

    return {arch: _build_trait_report(arch) for arch in discover_architectures()}


def get_model_architecture(model) -> str | None:
    """Infer the top-level `mlx_vlm` architecture name from a loaded model."""

    module = getattr(model, "__module__", "")
    if ".models." not in module:
        return None
    return module.split(".models.", 1)[1].split(".", 1)[0]


def get_compile_trait_report(model_or_arch) -> MLXVLMTraitReport | None:
    """Return the trait report for an architecture or loaded model."""

    arch = model_or_arch if isinstance(model_or_arch, str) else get_model_architecture(model_or_arch)
    if not arch:
        return None
    report = build_compile_trait_reports().get(arch)
    if report is None or isinstance(model_or_arch, str):
        return report

    backend_arches = get_backend_architectures(model_or_arch)
    if backend_arches == report.backend_arches:
        return report
    return _build_trait_report(arch, backend_arches=backend_arches)


def _iter_arch_python_module_names(arch: str) -> tuple[str, ...]:
    """Return importable Python module names for one installed architecture."""

    arch_dir = dict(_iter_arch_modules()).get(arch)
    if arch_dir is None or not arch_dir.exists():
        return ()

    module_names = []
    for path in sorted(arch_dir.rglob("*.py")):
        if "__pycache__" in path.parts or path.name.startswith("processing"):
            continue
        rel = path.relative_to(arch_dir)
        stem = rel.with_suffix("")
        if stem.name == "__init__":
            module_name = f"mlx_vlm.models.{arch}"
        else:
            module_name = f"mlx_vlm.models.{arch}." + ".".join(stem.parts)
        module_names.append(module_name)
    return tuple(dict.fromkeys(module_names))


def _iter_arch_imported_modules(arch: str) -> tuple[tuple[str, object], ...]:
    """Import available architecture modules for protocol discovery."""

    imported = []
    for module_name in _iter_arch_python_module_names(arch):
        module = _try_import_module(module_name)
        if module is None:
            continue
        imported.append((module_name, module))
    return tuple(imported)


def _safe_getsource(obj) -> str:
    try:
        return inspect.getsource(obj)
    except Exception:
        return ""


def _stringify_signature(callable_obj) -> str | None:
    try:
        return str(inspect.signature(callable_obj))
    except Exception:
        return None


def _discover_protocol_target_for_class(
    arch: str,
    module_name: str,
    cls,
    requirement: CompileProtocolRequirement,
    report: MLXVLMTraitReport,
) -> tuple[CompileProtocolTarget, ...]:
    """Return protocol targets discovered on one class."""

    if requirement.required_traits:
        matched_traits = tuple(
            trait for trait in requirement.required_traits if trait in report.pattern_traits
        )
        if not matched_traits:
            return ()
    else:
        matched_traits = ()

    lower_module_name = module_name.lower()
    if requirement.module_keywords and not any(
        keyword in lower_module_name for keyword in requirement.module_keywords
    ):
        return ()

    source = _safe_getsource(cls)
    targets = []
    for method_name in requirement.candidate_method_names:
        method = getattr(cls, method_name, None)
        if method is None or not callable(method):
            continue
        method_source = _safe_getsource(method)
        combined_source = source + "\n" + method_source
        missing_tokens = tuple(
            token for token in requirement.source_tokens if token not in combined_source
        )
        status = "protocol_matched" if not missing_tokens else "protocol_mismatch"
        targets.append(
            CompileProtocolTarget(
                protocol_name=requirement.name,
                arch=arch,
                module_name=module_name,
                class_name=getattr(cls, "__name__", repr(cls)),
                method_name=method_name,
                matched_traits=matched_traits,
                missing_source_tokens=missing_tokens,
                status=status,
                signature=_stringify_signature(method),
            )
        )
    return tuple(targets)


def _discover_protocol_target_for_module_functions(
    arch: str,
    module_name: str,
    module,
    requirement: CompileProtocolRequirement,
    report: MLXVLMTraitReport,
) -> tuple[CompileProtocolTarget, ...]:
    """Return protocol targets discovered on module-level helpers."""

    if requirement.required_traits:
        matched_traits = tuple(
            trait for trait in requirement.required_traits if trait in report.pattern_traits
        )
        if not matched_traits:
            return ()
    else:
        matched_traits = ()

    lower_module_name = module_name.lower()
    if requirement.module_keywords and not any(
        keyword in lower_module_name for keyword in requirement.module_keywords
    ):
        return ()

    module_source = _safe_getsource(module)
    targets = []
    for method_name in requirement.candidate_method_names:
        fn = getattr(module, method_name, None)
        if fn is None or not callable(fn) or inspect.isclass(fn):
            continue
        fn_source = _safe_getsource(fn)
        combined_source = module_source + "\n" + fn_source
        missing_tokens = tuple(
            token for token in requirement.source_tokens if token not in combined_source
        )
        status = "protocol_matched" if not missing_tokens else "protocol_mismatch"
        targets.append(
            CompileProtocolTarget(
                protocol_name=requirement.name,
                arch=arch,
                module_name=module_name,
                class_name="<module>",
                method_name=method_name,
                matched_traits=matched_traits,
                missing_source_tokens=missing_tokens,
                status=status,
                signature=_stringify_signature(fn),
            )
        )
    return tuple(targets)


def discover_compile_protocol_targets(
    model_or_arch,
) -> tuple[CompileProtocolTarget, ...]:
    """Discover patchable protocol targets for an arch or loaded model: new-family triage over installed mlx_vlm
    modules, listing matched protocols and missing source tokens."""

    arch = model_or_arch if isinstance(model_or_arch, str) else get_model_architecture(model_or_arch)
    if not arch:
        return ()
    report = get_compile_trait_report(model_or_arch if not isinstance(model_or_arch, str) else arch)
    if report is None:
        return ()

    targets = []
    for module_name, module in _iter_arch_imported_modules(arch):
        for requirement in list_protocol_requirements():
            targets.extend(
                _discover_protocol_target_for_module_functions(
                    arch,
                    module_name,
                    module,
                    requirement,
                    report,
                )
            )
        for _, cls in sorted(vars(module).items()):
            if not inspect.isclass(cls) or getattr(cls, "__module__", None) != module.__name__:
                continue
            for requirement in list_protocol_requirements():
                targets.extend(
                    _discover_protocol_target_for_class(
                        arch,
                        module_name,
                        cls,
                        requirement,
                        report,
                    )
                )
    unique = {}
    for target in targets:
        key = (
            target.protocol_name,
            target.module_name,
            target.class_name,
            target.method_name,
        )
        current = unique.get(key)
        if current is None or (current.status != "protocol_matched" and target.status == "protocol_matched"):
            unique[key] = target
    return tuple(sorted(unique.values(), key=lambda x: (x.protocol_name, x.module_name, x.class_name, x.method_name)))


def validate_compile_patchability(model_or_arch) -> CompilePatchabilityReport:
    """Validate whether a family is patchable by current generic compile protocols."""

    arch = model_or_arch if isinstance(model_or_arch, str) else get_model_architecture(model_or_arch)
    if not arch:
        return CompilePatchabilityReport(
            arch="unknown",
            support_state="unsupported",
            matched_bundles=(),
            suggested_patch_plan=(),
            discovered_targets=(),
            direct_protocols=(),
            inferred_protocols=(),
            satisfied_protocols=(),
            missing_protocols=(),
            blockers=("could not determine mlx_vlm architecture",),
        )

    report = get_compile_trait_report(model_or_arch if not isinstance(model_or_arch, str) else arch)
    qualification = get_compile_qualification(model_or_arch if not isinstance(model_or_arch, str) else arch)
    bundles = _matching_pattern_bundles(arch, report)
    targets = discover_compile_protocol_targets(model_or_arch if not isinstance(model_or_arch, str) else arch)
    direct_protocols = tuple(
        sorted(
            {
                target.protocol_name
                for target in targets
                if target.status == "protocol_matched"
            }
        )
    )
    planned_protocols = tuple(
        sorted(
            {
                protocol_name
                for bundle in bundles
                for protocol_name in bundle.protocol_names
            }
        )
    )
    inferred_protocols = tuple(
        protocol_name
        for protocol_name in planned_protocols
        if protocol_name not in direct_protocols
    )
    matched_protocols = tuple(
        sorted(set(direct_protocols) | set(inferred_protocols))
    )
    required_protocols = tuple(
        sorted(planned_protocols)
    )
    missing_protocols = tuple(
        protocol_name
        for protocol_name in required_protocols
        if protocol_name not in matched_protocols
    )
    blockers = []
    if qualification is not None and qualification.blocker_categories:
        blockers.append("static blockers: " + ", ".join(qualification.blocker_categories))
    if missing_protocols:
        blockers.append("missing protocols: " + ", ".join(missing_protocols))
    mismatches = [
        target
        for target in targets
        if target.status != "protocol_matched"
    ]
    if mismatches:
        blockers.append(
            "protocol mismatches: "
            + ", ".join(
                f"{target.protocol_name}@{target.class_name}.{target.method_name}"
                for target in mismatches[:8]
            )
        )

    return CompilePatchabilityReport(
        arch=arch,
        support_state=qualification.support_state if qualification is not None else "unsupported",
        matched_bundles=tuple(bundle.name for bundle in bundles),
        suggested_patch_plan=tuple(_resolve_compile_patch_plan(bundle) for bundle in bundles),
        discovered_targets=targets,
        direct_protocols=direct_protocols,
        inferred_protocols=inferred_protocols,
        satisfied_protocols=matched_protocols,
        missing_protocols=missing_protocols,
        blockers=tuple(blockers),
    )


def suggest_compile_patch_plan(model_or_arch) -> tuple[CompilePatchPlan, ...]:
    """Return the dry-run bundle plan that would be used for a family."""

    return validate_compile_patchability(model_or_arch).suggested_patch_plan


def find_similar_compile_families(
    model_or_arch,
    *,
    limit: int = 5,
    verified_only: bool = False,
) -> tuple[tuple[str, float, tuple[str, ...]], ...]:
    """Return nearby families by shared traits, bundles and protocols, to compare patchability and trace against a neighbor when adding a new family."""

    arch = model_or_arch if isinstance(model_or_arch, str) else get_model_architecture(model_or_arch)
    if not arch:
        return ()

    report = validate_compile_patchability(model_or_arch if not isinstance(model_or_arch, str) else arch)
    traits = set(get_compile_trait_report(model_or_arch if not isinstance(model_or_arch, str) else arch).pattern_traits)
    bundles = set(report.matched_bundles)
    protocols = set(report.satisfied_protocols)
    query_features = traits | bundles | protocols
    if not query_features:
        return ()

    qualifications = build_compile_qualifications()
    candidates = []
    for other_arch, other_report in build_compile_trait_reports().items():
        if other_arch == arch:
            continue
        qualification = qualifications.get(other_arch)
        if verified_only and (qualification is None or qualification.support_state != "supported_verified"):
            continue
        other_patchability = validate_compile_patchability(other_arch)
        other_features = (
            set(other_report.pattern_traits)
            | set(other_patchability.matched_bundles)
            | set(other_patchability.satisfied_protocols)
        )
        if not other_features:
            continue
        overlap = query_features & other_features
        if not overlap:
            continue
        score = len(overlap) / len(query_features | other_features)
        candidates.append(
            (
                other_arch,
                score,
                tuple(sorted(overlap)),
            )
        )
    candidates.sort(key=lambda item: (-item[1], item[0]))
    return tuple(candidates[: max(0, limit)])


def _build_compile_qualification(
    arch: str,
    trait_report: MLXVLMTraitReport | None = None,
) -> MLXVLMCompileQualification:
    """Build a user-facing compile qualification for one architecture."""

    report = trait_report or build_compile_trait_reports().get(arch)
    if report is None:
        return MLXVLMCompileQualification(
            arch=arch,
            training_compile=False,
            generation_compile=False,
            patched=False,
            blocker_categories=(),
            reason="architecture not discovered",
        )

    training_ok = arch in _VERIFIED_TRAINING_ARCHES
    generation_ok = arch in _VERIFIED_GENERATION_ARCHES
    patched = arch in _PATCHED_ARCHES
    matched_patterns = _matching_pattern_bundle_names(arch, report)
    support_state = _support_state(
        training_ok=training_ok,
        generation_ok=generation_ok,
        patched=patched,
        matched_patterns=matched_patterns,
    )
    installed_patterns = tuple(
        name for name in matched_patterns if name in _PATCHED_PATTERN_BUNDLES
    )

    if training_ok or generation_ok:
        ready = []
        if training_ok:
            ready.append("training")
        if generation_ok:
            ready.append("generation")
        reason = "explicitly qualified for " + " and ".join(ready)
    elif patched:
        reason = "patched but not yet verified"
    elif report.blocker_categories:
        reason = "compile blockers detected: " + ", ".join(report.blocker_categories)
    elif matched_patterns:
        reason = "pattern candidate pending verification: " + ", ".join(matched_patterns)
    else:
        reason = "architecture not yet qualified"

    extras = []
    if report.backend_arches:
        extras.append("backends=" + ",".join(report.backend_arches))
    if installed_patterns:
        extras.append("patterns=" + ",".join(installed_patterns))
    if report.verifier_hint:
        extras.append("verifier=" + report.verifier_hint)
    if report.blocker_categories and (training_ok or generation_ok):
        extras.append("residual blockers=" + ",".join(report.blocker_categories))
    if extras:
        reason += " (" + "; ".join(extras) + ")"

    return MLXVLMCompileQualification(
        arch=arch,
        training_compile=training_ok,
        generation_compile=generation_ok,
        patched=patched,
        blocker_categories=report.blocker_categories,
        reason=reason,
        verification_state=report.verification_state,
        support_state=support_state,
        backend_arches=report.backend_arches,
        installed_patterns=installed_patterns,
        trait_report=report,
    )


@lru_cache(maxsize=1)
def build_compile_qualifications() -> dict[str, MLXVLMCompileQualification]:
    """Build compile qualifications for every discovered architecture."""

    return {
        arch: _build_compile_qualification(arch, build_compile_trait_reports().get(arch))
        for arch in discover_architectures()
    }


def get_compile_qualification(model_or_arch) -> MLXVLMCompileQualification | None:
    """Return the compile qualification for an architecture or loaded model."""

    arch = model_or_arch if isinstance(model_or_arch, str) else get_model_architecture(model_or_arch)
    if not arch:
        return None
    if isinstance(model_or_arch, str):
        return build_compile_qualifications().get(arch)
    report = get_compile_trait_report(model_or_arch)
    return _build_compile_qualification(arch, report)


def get_backend_compile_qualifications(model_or_arch) -> tuple[MLXVLMCompileQualification, ...]:
    """Return compile qualifications for any nested backend architectures."""

    qualifications = []
    for backend_arch in get_backend_architectures(model_or_arch):
        qual = get_compile_qualification(backend_arch)
        if qual is not None:
            qualifications.append(qual)
    return tuple(qualifications)


def _defined_beside_gated_delta_update(module) -> bool:
    """Mamba/SSM mixers carry the same gate-decay parameters but never bind it."""
    return hasattr(sys.modules.get(type(module).__module__), "gated_delta_update")


def _module_is_gated_delta(module) -> bool:
    """Match gated-delta (GDN linear attention) layers structurally: most name
    themselves after the recurrence, but GLM-5.x calls it `Glm5NextLinearAttention`."""
    if not (hasattr(module, "A_log") and hasattr(module, "dt_bias")):
        return False
    return (
        "delta" in type(module).__name__.lower()
        or _defined_beside_gated_delta_update(module)
    )


def model_has_gated_delta_layers(model) -> bool:
    """Whether any module in the model is a gated-delta recurrence layer."""
    try:
        modules = model.named_modules()
    except Exception:
        return False
    return any(_module_is_gated_delta(module) for _, module in modules)


def model_has_qwen35_attention_layers(model) -> bool:
    """qwen4_exp reuses mlx-vlm's Qwen3.5 attention class under its own model_type."""
    try:
        modules = model.named_modules()
    except Exception:
        return False
    return any(any(b.__name__ == "Qwen3_5Attention" for b in type(m).__mro__)
               for _, m in modules)


def _model_repo_training_compile_block_reason(model_or_arch) -> str | None:
    """Repo-specific reason to stay eager for training; separate from arch qualification, since a patchable arch can
    still fail real training on an unresolved runtime issue."""

    if isinstance(model_or_arch, str):
        return None
    repo = str(getattr(model_or_arch, "_hf_repo", "") or "").lower()
    if not repo:
        return None
    for needle, reason in _MODEL_REPO_TRAINING_COMPILE_BLOCKLIST:
        if needle in repo:
            return reason
    return None


def _ple_storage_block_reason(model_or_arch) -> str | None:
    config = getattr(model_or_arch, "config", None)
    # Text-only checkpoints (qwen4_moe_text) carry the text config at the top level.
    text = (config.get("text_config") if isinstance(config, dict) else getattr(config, "text_config", None)) or config
    storage = text.get("ple_storage") if isinstance(text, dict) else getattr(text, "ple_storage", None)
    return "per-layer n-gram rows are read from disk on the host (ple_storage)" if storage else None


def _normalize_policy_mode(mode: str | None) -> str:
    """Normalize user-facing compile mode aliases to the internal enum."""

    aliases = {
        None: "best_effort",
        "default": "best_effort",
        "best_effort": "best_effort",
        "best-effort": "best_effort",
        "strict": "strict",
        "eager": "eager",
        "off": "eager",
        "disable": "eager",
        "disabled": "eager",
        "none": "eager",
    }
    normalized = aliases.get(mode, mode)
    if normalized not in {"best_effort", "strict", "eager"}:
        raise ValueError(f"Unsupported MLX VLM compile mode: {mode!r}")
    return normalized


def _normalize_override_items(
    overrides: Mapping[str, str] | Iterable[tuple[str, str]] | str | None,
) -> tuple[tuple[str, str], ...]:
    """Normalize architecture/backend override mappings from CLI or config."""

    if overrides is None:
        return ()
    if isinstance(overrides, str):
        items = []
        for item in overrides.split(","):
            item = item.strip()
            if not item:
                continue
            key, _, value = item.partition("=")
            if not _:
                raise ValueError(
                    "Compile overrides must use 'name=mode' entries."
                )
            items.append((key.strip(), value.strip()))
    elif isinstance(overrides, Mapping):
        items = list(overrides.items())
    else:
        items = list(overrides)

    normalized = []
    for name, mode in items:
        normalized.append((str(name), _normalize_policy_mode(str(mode))))
    return tuple(normalized)


def build_compile_policy(
    policy: MLXVLMCompilePolicy | None = None,
    args=None,
) -> MLXVLMCompilePolicy:
    """Build the normalized compile policy from config objects or CLI args."""

    if policy is not None:
        return MLXVLMCompilePolicy(
            mode=_normalize_policy_mode(policy.mode),
            arch_overrides=_normalize_override_items(policy.arch_overrides),
            backend_overrides=_normalize_override_items(policy.backend_overrides),
        )

    compile_enabled = True if args is None else bool(getattr(args, "compile", True))
    mode = "eager" if not compile_enabled else getattr(args, "compile_mode", "best_effort")
    return MLXVLMCompilePolicy(
        mode=_normalize_policy_mode(mode),
        arch_overrides=_normalize_override_items(
            None if args is None else getattr(args, "compile_arch_overrides", None)
        ),
        backend_overrides=_normalize_override_items(
            None if args is None else getattr(args, "compile_backend_overrides", None)
        ),
    )


def _resolve_effective_policy_mode(
    arch: str,
    backend_arches: tuple[str, ...],
    policy: MLXVLMCompilePolicy,
) -> str:
    """Resolve the final policy mode after arch/backend overrides are applied."""

    arch_overrides = dict(policy.arch_overrides)
    backend_overrides = dict(policy.backend_overrides)
    if arch in arch_overrides:
        return arch_overrides[arch]

    backend_modes = [backend_overrides[name] for name in backend_arches if name in backend_overrides]
    if "eager" in backend_modes:
        return "eager"
    if "strict" in backend_modes:
        return "strict"
    return policy.mode


def _arch_matches_prefixes(arch: str, prefixes: tuple[str, ...]) -> bool:
    return bool(prefixes) and arch.startswith(prefixes)


_QWEN_LIKE_MERGE_ARCHES = frozenset(
    {"qwen2_vl", "qwen2_5_vl", "glm_ocr", "paddleocr_vl"}
)
_MASKED_SCATTER_PATCH_ARCHES = frozenset(
    {"gemma3", "gemma4", "idefics2", "idefics3"}
)
_IDEFICS_SHARED_PATCH_ARCHES = frozenset({"idefics2", "idefics3"})


def _adapter_matches(
    adapter: CompilePatchAdapter,
    arch: str,
    report: MLXVLMTraitReport,
) -> bool:
    """Whether an adapter applies to one arch: exact names (exceptions), name prefixes (family naming), or required traits (semantic reuse)."""

    if arch in adapter.arch_names:
        return True
    if _arch_matches_prefixes(arch, adapter.arch_prefixes):
        return True
    if not adapter.required_traits:
        return False
    return any(trait in report.pattern_traits for trait in adapter.required_traits)


def _adapter_names_for_arch(arch: str, report: MLXVLMTraitReport | None = None) -> tuple[str, ...]:
    """Return matching adapter names for one architecture."""

    report = report or build_compile_trait_reports().get(arch)
    if report is None:
        return ()

    names = []
    for adapter in list_compile_patch_adapters():
        if _adapter_matches(adapter, arch, report):
            names.append(adapter.name)
    return tuple(dict.fromkeys(names))


def _recommend_compile_settings(
    model_or_arch,
    *,
    qualification: MLXVLMCompileQualification | None = None,
    decision: ResolvedTrainingCompileDecision | None = None,
    args=None,
) -> tuple[CompileSettingRecommendation, ...]:
    """Conservative compile-aware training setting recommendations, limited to settings that materially affect compiled training stability or memory."""

    arch = model_or_arch if isinstance(model_or_arch, str) else get_model_architecture(model_or_arch)
    report = get_compile_trait_report(model_or_arch if arch else "")
    qualification = qualification or get_compile_qualification(model_or_arch if arch else "")
    recommendations: list[CompileSettingRecommendation] = []

    def add(setting: str, value, reason: str) -> None:
        recommendations.append(
            CompileSettingRecommendation(
                setting=setting,
                recommended_value=value,
                reason=reason,
            )
        )

    compile_requested = bool(getattr(args, "compile", True)) if args is not None else True
    if compile_requested and report is not None and report.pattern_traits:
        if getattr(args, "gradient_checkpointing", True) is False:
            add(
                "gradient_checkpointing",
                True,
                "Compiled multimodal training is substantially more memory-stable with gradient checkpointing enabled.",
            )
        if getattr(args, "use_cce", True) is False and any(
            trait in report.pattern_traits
            for trait in (
                "qwen_like_image_merge",
                "qwen3_deepstack_multimodal",
                "masked_scatter_multimodal",
                "padded_image_filtering",
                "phi4_multimodal_spans",
            )
        ):
            add(
                "use_cce",
                True,
                "CCE is the preferred compiled training loss path for these multimodal families and generally gives safer memory behavior.",
            )

    if decision is not None and not decision.enabled:
        add(
            "compile",
            False,
            f"Compile should stay disabled for this run ({decision.reason}).",
        )
    elif qualification is not None and qualification.support_state == "supported_inferred":
        add(
            "compile_mode",
            "best_effort",
            "This family matches reusable compile patterns but is not explicitly verified yet, so best-effort mode is safer than strict mode.",
        )

    return tuple(recommendations)


def resolve_training_compile(
    model_or_arch,
    policy: MLXVLMCompilePolicy | None = None,
    args=None,
    use_cce=None,
) -> ResolvedTrainingCompileDecision:
    """Resolve whether training uses `mx.compile`: normalize policy, check the repo blocklist, require main and backend
    archs training-qualified, then enable it or fall back to eager or raise depending on policy strictness."""

    arch = model_or_arch if isinstance(model_or_arch, str) else get_model_architecture(model_or_arch)
    compiled_policy = build_compile_policy(policy=policy, args=args)
    patch_mode = normalize_mlx_patch_mode(
        getattr(
            args,
            "patch_mode",
            getattr(model_or_arch, "_unsloth_patch_mode", "patched"),
        )
    )

    def finalize(
        *,
        arch_name: str,
        enabled: bool,
        policy_mode: str,
        fallback_allowed: bool,
        strict_requested: bool,
        should_raise: bool,
        reason: str,
        qualification: MLXVLMCompileQualification | None,
        backend_qualifications: tuple[MLXVLMCompileQualification, ...] = (),
    ) -> ResolvedTrainingCompileDecision:
        support_state = qualification.support_state if qualification is not None else "unsupported"
        recommendations = _recommend_compile_settings(
            model_or_arch,
            qualification=qualification,
            decision=None,
            args=args,
        )
        decision = ResolvedTrainingCompileDecision(
            arch=arch_name,
            enabled=enabled,
            policy_mode=policy_mode,
            fallback_allowed=fallback_allowed,
            strict_requested=strict_requested,
            should_raise=should_raise,
            reason=reason,
            qualification=qualification,
            backend_qualifications=backend_qualifications,
            support_state=support_state,
            setting_recommendations=recommendations,
            patch_mode=patch_mode,
        )
        recommendations = _recommend_compile_settings(
            model_or_arch,
            qualification=qualification,
            decision=decision,
            args=args,
        )
        return ResolvedTrainingCompileDecision(
            arch=decision.arch,
            enabled=decision.enabled,
            policy_mode=decision.policy_mode,
            fallback_allowed=decision.fallback_allowed,
            strict_requested=decision.strict_requested,
            should_raise=decision.should_raise,
            reason=decision.reason,
            qualification=decision.qualification,
            backend_qualifications=decision.backend_qualifications,
            support_state=decision.support_state,
            setting_recommendations=recommendations,
            patch_mode=decision.patch_mode,
        )

    if not arch:
        return finalize(
            arch_name="unknown",
            enabled=False,
            policy_mode=compiled_policy.mode,
            fallback_allowed=compiled_policy.mode == "best_effort",
            strict_requested=compiled_policy.mode == "strict",
            should_raise=compiled_policy.mode == "strict",
            reason="could not determine mlx_vlm architecture",
            qualification=None,
        )

    if patch_mode == "unpatched":
        return finalize(
            arch_name=arch,
            enabled=False,
            policy_mode="eager",
            fallback_allowed=False,
            strict_requested=False,
            should_raise=False,
            reason="compile patches disabled by patch_mode=unpatched",
            qualification=get_compile_qualification(model_or_arch),
            backend_qualifications=get_backend_compile_qualifications(model_or_arch),
        )

    qualification = get_compile_qualification(model_or_arch)
    backend_qualifications = get_backend_compile_qualifications(model_or_arch)
    backend_arches = tuple(qual.arch for qual in backend_qualifications)
    policy_mode = _resolve_effective_policy_mode(arch, backend_arches, compiled_policy)
    strict_requested = policy_mode == "strict"
    fallback_allowed = policy_mode == "best_effort"

    if policy_mode == "eager":
        return finalize(
            arch_name=arch,
            enabled=False,
            policy_mode=policy_mode,
            fallback_allowed=False,
            strict_requested=False,
            should_raise=False,
            reason="compile disabled by policy",
            qualification=qualification,
            backend_qualifications=backend_qualifications,
        )

    model_block_reason = (_model_repo_training_compile_block_reason(model_or_arch)
                          or _ple_storage_block_reason(model_or_arch))
    if model_block_reason is not None:
        return finalize(
            arch_name=arch,
            enabled=False,
            policy_mode=policy_mode,
            fallback_allowed=fallback_allowed,
            strict_requested=strict_requested,
            should_raise=strict_requested,
            reason=model_block_reason,
            qualification=qualification,
            backend_qualifications=backend_qualifications,
        )

    backend_blockers = [
        qual.arch for qual in backend_qualifications if not qual.training_compile
    ]
    if qualification is None:
        reason = "architecture not discovered"
        return finalize(
            arch_name=arch,
            enabled=False,
            policy_mode=policy_mode,
            fallback_allowed=fallback_allowed,
            strict_requested=strict_requested,
            should_raise=strict_requested,
            reason=reason,
            qualification=qualification,
            backend_qualifications=backend_qualifications,
        )
    if not qualification.training_compile:
        reason = qualification.reason
        return finalize(
            arch_name=arch,
            enabled=False,
            policy_mode=policy_mode,
            fallback_allowed=fallback_allowed,
            strict_requested=strict_requested,
            should_raise=strict_requested,
            reason=reason,
            qualification=qualification,
            backend_qualifications=backend_qualifications,
        )
    if backend_blockers:
        reason = "backend compile not qualified: " + ", ".join(backend_blockers)
        return finalize(
            arch_name=arch,
            enabled=False,
            policy_mode=policy_mode,
            fallback_allowed=fallback_allowed,
            strict_requested=strict_requested,
            should_raise=strict_requested,
            reason=reason,
            qualification=qualification,
            backend_qualifications=backend_qualifications,
        )
    host_reads = _CCE_ONLY_TRAINING_COMPILE_ARCHES.get(arch)
    if use_cce is None:
        use_cce = getattr(args, "use_cce", True)
    if host_reads is not None and use_cce is False:
        return finalize(
            arch_name=arch,
            enabled=False,
            policy_mode=policy_mode,
            fallback_allowed=fallback_allowed,
            strict_requested=strict_requested,
            should_raise=strict_requested,
            reason=f"use_cce=False reads {host_reads} on the host",
            qualification=qualification,
            backend_qualifications=backend_qualifications,
        )
    return finalize(
        arch_name=arch,
        enabled=True,
        policy_mode=policy_mode,
        fallback_allowed=fallback_allowed,
        strict_requested=strict_requested,
        should_raise=False,
        reason="compile enabled",
        qualification=qualification,
        backend_qualifications=backend_qualifications,
    )


def _invalidate_qualification_cache():
    """Clear cached trait/qualification reports after patch installation."""

    build_compile_trait_reports.cache_clear()
    build_compile_qualifications.cache_clear()


def _record_patch_binding(kind: str, cls, name: str) -> None:
    """Record one concrete runtime patch binding for maintainer tracing."""

    _PATCH_BINDINGS.add(
        (
            kind,
            getattr(cls, "__module__", "<unknown>"),
            getattr(cls, "__name__", repr(cls)),
            name,
        )
    )


def _patch_staticmethod(cls, name, fn):
    """Replace a class staticmethod only when it is not already patched."""

    current = getattr(cls, name, None)
    if current is fn:
        return
    setattr(cls, name, staticmethod(fn))
    _record_patch_binding("staticmethod", cls, name)


def _patch_method(cls, name, fn):
    """Replace a class method only when it is not already patched."""

    current = getattr(cls, name, None)
    if current is fn:
        return
    setattr(cls, name, fn)
    _record_patch_binding("method", cls, name)


def _try_import_module(module_name: str):
    """Best-effort import of optional mlx_vlm modules, returning None silently since not every architecture is
    installed; keeps the patch registry idempotent across environments."""

    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _install_safe_fused_sdpa_mask_patches():
    """Work around MLX SDPA NaN gradients on fully masked query rows.

    Patches `mx.fast.scaled_dot_product_attention` itself so every direct
    mlx-vlm caller inherits the fix. Upstream bug: an additive float mask with
    a fully `-inf` query row gives finite forward but non-finite backward.
    Fix: clear fully masked rows before SDPA, zero those output rows after.
    """
    fast_ns = getattr(mx, "fast", None)
    current = getattr(fast_ns, "scaled_dot_product_attention", None) if fast_ns is not None else None
    if current is None or getattr(fast_ns, "_unsloth_safe_sdpa_mask_patch", False):
        return

    original_fast_sdpa = current

    # why: no @mx.compile — already reached from inside step_fn; nesting
    # mx.compile around **kwargs corrupts VLM gradients.
    @wraps(original_fast_sdpa)
    def safe_scaled_dot_product_attention(q, k, v, scale=1.0, mask=None, **kwargs):
        row_all_masked = None
        if mask is not None and hasattr(mask, "dtype") and mx.issubdtype(mask.dtype, mx.floating):
            # Clear all-masked rows before SDPA (avoids the unstable backward),
            # zero them in the output after. Only true -inf rows count: large
            # finite negative biases (-1e9, -1e30) are valid and pass through.
            row_all_masked = mx.all(
                mx.logical_and(mx.logical_not(mx.isfinite(mask)), mask < 0),
                axis=-1,
            )
            mask = mx.where(
                mx.expand_dims(row_all_masked, axis=-1),
                mx.zeros_like(mask),
                mask,
            )

        out = original_fast_sdpa(q, k, v, scale=scale, mask=mask, **kwargs)
        if row_all_masked is not None:
            out = mx.where(
                mx.expand_dims(row_all_masked, axis=-1),
                mx.zeros_like(out),
                out,
            )
        return out

    # wraps copies the training wrapper's teardown marker, whose release would drop this wrapper.
    safe_scaled_dot_product_attention.__dict__.pop("_unsloth_original", None)
    from . import attention
    attention._register_sdpa_guard(safe_scaled_dot_product_attention, current)
    fast_ns.scaled_dot_product_attention = safe_scaled_dot_product_attention
    fast_ns._unsloth_safe_sdpa_mask_patch = True


def _merge_special_token_features(
    image_token_id,
    video_token_id,
    image_features,
    inputs_embeds,
    input_ids,
):
    import mlx.core as mx

    if image_features.ndim == 3 and image_features.shape[0] == 1:
        image_features = image_features[0]
    elif image_features.ndim > 2:
        image_features = image_features.reshape((-1, image_features.shape[-1]))

    special_mask = input_ids == image_token_id
    if video_token_id is not None:
        special_mask = mx.logical_or(special_mask, input_ids == video_token_id)

    return _merge_sequence_mask_features(special_mask, image_features, inputs_embeds)


def _flatten_feature_rows(feature_rows, hidden_dim):
    """Upstream scatters elements, so a leading or folded axis is only a reshape."""

    if feature_rows.ndim == 2 and feature_rows.shape[-1] == hidden_dim:
        return feature_rows
    return feature_rows.reshape((-1, hidden_dim))


def _raise_on_feature_count_mismatch(mask, feature_rows, inputs_embeds, exact=True):
    """Each tower's upstream count check: counts must be equal, or with exact=False no feature shortfall is allowed; a
    traced mask is left alone since it needs host values."""

    import mlx.core as mx

    try:
        tokens = int(mx.sum(mask.astype(mx.int32)).item())
    except Exception:
        return
    # Placeholders the features can fill (rows, or minimax's elements / hidden).
    features, remainder = divmod(feature_rows.size, inputs_embeds.shape[-1])
    if remainder:
        features = 0
    if tokens != features if exact else tokens > features:
        raise ValueError(
            "Unsloth MLX: image features and image tokens do not match: "
            f"tokens={tokens}, features={features}. A max_seq_length shorter "
            "than the prompt can truncate an image span; increase it."
        )


def _merge_sequence_mask_features(
    sequence_mask,
    feature_rows,
    inputs_embeds,
):
    import mlx.core as mx

    if sequence_mask.dtype != mx.bool_:
        sequence_mask = sequence_mask.astype(mx.bool_)

    hidden_dim = inputs_embeds.shape[-1]
    feature_rows = _flatten_feature_rows(feature_rows, hidden_dim)
    flat_mask = sequence_mask.reshape((-1,))
    flat_inputs = inputs_embeds.reshape((-1, hidden_dim))

    # Map each masked sequence position to the next feature row.
    feature_indices = mx.cumsum(flat_mask.astype(mx.int32)) - 1
    if feature_rows.shape[0] > 0:
        feature_indices = mx.minimum(mx.maximum(feature_indices, 0), feature_rows.shape[0] - 1)
        gathered = feature_rows[feature_indices]
    else:
        gathered = mx.zeros_like(flat_inputs)

    flat_out = mx.where(mx.expand_dims(flat_mask, axis=-1), gathered, flat_inputs)
    return flat_out.reshape(inputs_embeds.shape), mx.expand_dims(sequence_mask, axis=-1)


def _interleave_media_features(input_ids, image_token_id, video_token_id, image_features, video_features):
    """Image and video feature rows in placeholder order, the single stream the Qwen merges expect."""

    import mlx.core as mx

    hidden_dim = image_features.shape[-1]
    image_features = _flatten_feature_rows(image_features, hidden_dim)
    video_features = _flatten_feature_rows(video_features, hidden_dim)
    flat_ids = input_ids.reshape((-1,))
    is_image = flat_ids == image_token_id
    is_video = flat_ids == video_token_id
    image_rows = mx.cumsum(is_image.astype(mx.int32)) - 1
    video_rows = mx.cumsum(is_video.astype(mx.int32)) - 1
    image_rows = mx.clip(image_rows, 0, max(image_features.shape[0] - 1, 0))
    video_rows = mx.clip(video_rows, 0, max(video_features.shape[0] - 1, 0))
    per_token = mx.where(
        mx.expand_dims(is_image, -1), image_features[image_rows], video_features[video_rows]
    )
    visual = mx.logical_or(is_image, is_video)
    total = image_features.shape[0] + video_features.shape[0]
    # Non-placeholder positions all land in one spare row, dropped below; a scatter keeps it traceable.
    slots = mx.where(visual, mx.cumsum(visual.astype(mx.int32)) - 1, total)
    rows = mx.zeros((total + 1, hidden_dim), dtype=per_token.dtype)
    rows = rows.at[slots].add(per_token * mx.expand_dims(visual, -1).astype(per_token.dtype))
    return rows[:total]


def _encode_media_streams(encode, pixel_values, kwargs, input_ids, image_token_id, video_token_id):
    """For a batch holding both images and videos, one tower pass per stream (as HF does), rows interleaved in
    placeholder order; None otherwise. `encode(pixels, grid)` returns features, or (features, per-layer list)."""

    # Grids, not pixels: a video-only batch arrives with its clips copied into `pixel_values`.
    if not _holds_both_media(kwargs) or kwargs.get("cached_image_features") is not None:
        return None
    image = encode(pixel_values, kwargs["image_grid_thw"])
    video = encode(kwargs["pixel_values_videos"].astype(pixel_values.dtype), kwargs["video_grid_thw"])

    def interleave(image_part, video_part):
        return _interleave_media_features(
            input_ids, image_token_id, video_token_id, image_part, video_part
        )

    if not isinstance(image, tuple):
        return interleave(image, video)
    features = interleave(image[0], video[0])
    layers = image[1]
    if layers is not None:
        layers = [interleave(a, b) for a, b in zip(layers, video[1])]
    return features, layers


def _merge_exclusive_special_token_features(
    image_token_id,
    video_token_id,
    image_features,
    inputs_embeds,
    input_ids,
):
    """Image placeholders, else video ones; upstream's host choice done via `mx.where`."""

    import mlx.core as mx

    special_mask = input_ids == image_token_id
    if video_token_id is not None:
        special_mask = mx.where(
            mx.sum(special_mask) == 0, input_ids == video_token_id, special_mask
        )
    # Upstream refuses only a shortfall.
    _raise_on_feature_count_mismatch(
        special_mask, image_features, inputs_embeds, exact=False
    )
    merged, _ = _merge_sequence_mask_features(
        special_mask, image_features, inputs_embeds
    )
    return merged


def _merge_special_token_features_only(
    image_token_id,
    video_token_id,
    image_features,
    inputs_embeds,
    input_ids,
):
    outputs, _ = _merge_special_token_features(
        image_token_id,
        video_token_id,
        image_features,
        inputs_embeds,
        input_ids,
    )
    return outputs


def _merge_replacement_segments(inputs_embeds, replacements_by_batch):
    batch_size = inputs_embeds.shape[0]
    merged_batches = []
    max_len = 0

    for batch_idx in range(batch_size):
        cur_embeds = inputs_embeds[batch_idx]
        replacements = sorted(replacements_by_batch[batch_idx], key=lambda item: item[0])
        parts = []
        prev = 0
        seq_len = int(cur_embeds.shape[0])
        for start, end, features in replacements:
            start = int(start)
            end = int(end)
            if start > prev:
                parts.append(cur_embeds[prev:start])
            parts.append(features.astype(cur_embeds.dtype))
            prev = end
        if prev < seq_len:
            parts.append(cur_embeds[prev:])
        merged = mx.concatenate(parts, axis=0) if parts else cur_embeds
        merged_batches.append(merged)
        max_len = max(max_len, int(merged.shape[0]))

    if batch_size == 1:
        return merged_batches[0][None, :]

    hidden_dim = int(inputs_embeds.shape[-1])
    padded = mx.zeros((batch_size, max_len, hidden_dim), dtype=inputs_embeds.dtype)
    for idx, embeds in enumerate(merged_batches):
        padded[idx, : embeds.shape[0]] = embeds
    return padded


def _masked_scatter_no_numpy(final_embedding, image_mask_expanded, scaled_image_features):
    """Compile-safe replacement for masked_scatter-style multimodal merges, in pure MLX array ops (no NumPy, no mutation) so it runs under mx.compile and backward."""

    import mlx.core as mx

    final_shape = final_embedding.shape
    flat_mask = image_mask_expanded.reshape((-1,))
    flat_output = final_embedding.reshape((-1,))
    flat_features = scaled_image_features.reshape((-1,))

    feature_indices = mx.cumsum(flat_mask.astype(mx.int32)) - 1
    if flat_features.shape[0] > 0:
        feature_indices = mx.minimum(mx.maximum(feature_indices, 0), flat_features.shape[0] - 1)
        gathered = flat_features[feature_indices]
    else:
        gathered = mx.zeros_like(flat_output)

    flat_output = mx.where(flat_mask, gathered, flat_output)
    return flat_output.reshape(final_shape)


def _tolist_if_needed(values):
    """Convert MLX/NumPy metadata arrays to Python lists when available."""

    if hasattr(values, "tolist"):
        return values.tolist()
    return values


def _grid_to_tuple(grid_thw):
    """Normalize `(t, h, w)` vision grid metadata to immutable Python tuples."""

    if grid_thw is None:
        return ()
    grid_thw = _tolist_if_needed(grid_thw)
    return tuple(tuple(int(x) for x in item) for item in grid_thw)


def _size_pairs_to_tuple(values):
    """Normalize `(h, w)` metadata pairs to immutable Python tuples."""

    if values is None:
        return ()
    values = _tolist_if_needed(values)
    return tuple(tuple(int(x) for x in item) for item in values)


def _positions_to_tuple(positions):
    """Normalize 2-column position metadata to immutable Python tuples."""

    if positions is None:
        return ()
    positions = _tolist_if_needed(positions)
    return tuple((int(item[0]), int(item[1])) for item in positions)


def _positions_per_batch_to_tuple(positions):
    """Normalize batched 1D position metadata to immutable Python tuples."""

    if positions is None:
        return ()
    positions = _tolist_if_needed(positions)
    return tuple(
        tuple(int(pos) for pos in batch_positions)
        for batch_positions in positions
    )


def _spans_per_batch_to_tuple(spans):
    """Normalize batched `(start, end)` span metadata to Python tuples."""

    if spans is None:
        return ()
    spans = _tolist_if_needed(spans)
    return tuple(
        tuple((int(start), int(end)) for start, end in batch_spans)
        for batch_spans in spans
    )


def _lengths_to_tuple(lengths):
    """Normalize 1D length metadata to immutable Python tuples."""

    if lengths is None:
        return None
    lengths = _tolist_if_needed(lengths)
    return tuple(int(x) for x in lengths)


def _split_points(cu_seqlens):
    """Return Python split indices from cumulative sequence lengths."""

    if isinstance(cu_seqlens, (tuple, list)):
        return list(cu_seqlens[1:-1])
    return cu_seqlens[1:-1].tolist()


def _build_cu_seqlens(grid_thw):
    """Build cumulative sequence lengths from normalized `(t, h, w)` grids."""

    cu_seqlens = [0]
    total = 0
    for num_frames, height, width in grid_thw:
        frame_tokens = int(height) * int(width)
        for _ in range(int(num_frames)):
            total += frame_tokens
            cu_seqlens.append(total)
    return tuple(cu_seqlens)


def _attach_position_ids(features, position_ids):
    """Attach explicit position ids to an embeddings feature container."""

    if position_ids is not None:
        features.position_ids = position_ids
    return features


def _holds_both_media(kwargs):
    return kwargs.get("image_grid_thw") is not None and kwargs.get("video_grid_thw") is not None


def _collated_mixed_media(kwargs):
    """A collated batch with images and videos, which upstream Qwen embedders encode as one stream."""
    return _holds_both_media(kwargs) and kwargs.get("position_ids") is not None


def _explicit_position_embedding_adapter(original, replacement):
    """Use Zoo's explicit-position path while training, and for collated mixed-media batches."""

    @wraps(original)
    def patched(self, input_ids=None, pixel_values=None, **kwargs):
        use_replacement = (
            getattr(self, "training", False) and kwargs.get("position_ids") is not None
        ) or _collated_mixed_media(kwargs)
        if not use_replacement:
            return original(self, input_ids, pixel_values, **kwargs)
        return replacement(self, input_ids, pixel_values, **kwargs)

    patched._unsloth_static_vlm_metadata = ("image_grid_thw", "video_grid_thw")
    patched._unsloth_static_metadata_with_positions = True
    return patched


def _patch_explicit_position_embeddings(model_cls, replacement):
    adapted = _explicit_position_embedding_adapter(model_cls.get_input_embeddings, replacement)
    _patch_method(model_cls, "get_input_embeddings", adapted)


def _qwen_kwargs_lookup(node, key):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "kwargs"
        and node.func.attr == "get"
        and bool(node.args)
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == key
    )


def _qwen_pixel_none_guard(node):
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "pixel_values"
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.Is)
        and len(node.test.comparators) == 1
        and isinstance(node.test.comparators[0], ast.Constant)
        and node.test.comparators[0].value is None
    )


def _qwen_video_tensor_access(node):
    if isinstance(node, (ast.Name, ast.arg)):
        name = node.id if isinstance(node, ast.Name) else node.arg
        return name == "pixel_values_videos"
    if isinstance(node, ast.Call):
        return (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "kwargs"
            and bool(node.args)
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "pixel_values_videos"
        )
    if isinstance(node, ast.Subscript):
        return (
            isinstance(node.value, ast.Name)
            and node.value.id == "kwargs"
            and isinstance(node.slice, ast.Constant)
            and node.slice.value == "pixel_values_videos"
        )
    return False


def _qwen_video_tensor_contract(source):
    try:
        tree = ast.parse(textwrap.dedent(source))
    except (IndentationError, SyntaxError):
        return None
    function = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef)),
        None,
    )
    if function is None:
        return None
    has_grid_lookup = False
    pixel_none_guards = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if (
                any(
                    isinstance(target, ast.Name)
                    and target.id == "video_grid_thw"
                    for target in targets
                )
                and _qwen_kwargs_lookup(node.value, "video_grid_thw")
            ):
                has_grid_lookup = True
        if _qwen_pixel_none_guard(node):
            pixel_none_guards.append(node)
    if not has_grid_lookup or not pixel_none_guards:
        return None

    video_accesses = [
        node for node in ast.walk(tree) if _qwen_video_tensor_access(node)
    ]
    native_fallbacks = []
    for guard in pixel_none_guards:
        for statement in guard.body:
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else [statement.target]
            )
            if (
                any(
                    isinstance(target, ast.Name)
                    and target.id == "pixel_values"
                    for target in targets
                )
                and _qwen_kwargs_lookup(statement.value, "pixel_values_videos")
            ):
                native_fallbacks.append(statement.value)
    if native_fallbacks:
        first_guard_body = pixel_none_guards[0].body
        first_statement = first_guard_body[0] if first_guard_body else None
        if (
            len(native_fallbacks) == 1
            and function.body
            and function.body[0] is pixel_none_guards[0]
            and isinstance(first_statement, (ast.Assign, ast.AnnAssign))
            and first_statement.value is native_fallbacks[0]
            and video_accesses == native_fallbacks
        ):
            return "fixed"
        return None
    if video_accesses:
        return None
    legacy_guards = [
        guard
        for guard in pixel_none_guards
        if guard in function.body
        and any(
            isinstance(node, ast.Return)
            for statement in guard.body
            for node in ast.walk(statement)
        )
    ]
    if len(legacy_guards) != 1:
        return None
    guard_index = function.body.index(legacy_guards[0])
    prelude_names = []
    for statement in function.body[:guard_index]:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            return None
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else [statement.target]
        )
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            return None
        prelude_names.append(targets[0].id)
    if tuple(prelude_names) == (
        "image_grid_thw",
        "video_grid_thw",
        "mask",
        "grid_thw",
    ):
        return "legacy"
    return None


def _qwen_video_signature_supported(original):
    try:
        parameters = inspect.signature(
            original,
            follow_wrapped=False,
        ).parameters
    except (TypeError, ValueError):
        return False
    keyword_kinds = {
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    }
    return (
        all(
            parameters.get(name) is not None
            and parameters[name].kind in keyword_kinds
            for name in ("input_ids", "pixel_values")
        )
        and any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
    )


def _qwen_video_contract_matches(original, expected):
    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        return False
    return (
        _qwen_video_signature_supported(original)
        and _qwen_video_tensor_contract(source) == expected
    )


def _qwen_video_tensor_adapter(original):
    """Route processor-owned video pixels into legacy Qwen embedding calls."""

    if getattr(original, "_unsloth_qwen_video_tensor", False):
        return original
    underlying = inspect.unwrap(original)
    if (
        not _qwen_video_signature_supported(original)
        or not _qwen_video_contract_matches(underlying, "legacy")
    ):
        return original

    @wraps(original)
    def patched(self, input_ids=None, pixel_values=None, **kwargs):
        if pixel_values is None:
            video_pixels = kwargs.get("pixel_values_videos")
            if video_pixels is not None:
                pixel_values = video_pixels
        return original(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            **kwargs,
        )

    patched._unsloth_qwen_video_tensor = True
    return patched


def _patch_qwen_video_tensor(model_cls):
    original = model_cls.get_input_embeddings
    adapted = _qwen_video_tensor_adapter(original)
    if adapted is not original:
        _patch_method(model_cls, "get_input_embeddings", adapted)


_QWEN_VIDEO_TENSOR_OWNER_MODULES = (
    "mlx_vlm.models.qwen2_vl.qwen2_vl",
    "mlx_vlm.models.qwen2_5_vl.qwen2_5_vl",
    "mlx_vlm.models.qwen3_5.qwen3_5",
    "mlx_vlm.models.qwen3_vl_moe.qwen3_vl_moe",
)


def _install_qwen_video_tensor_patches():
    """Patch only Qwen owners with the legacy processor/model video split."""

    for module_name in _QWEN_VIDEO_TENSOR_OWNER_MODULES:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        model_cls = getattr(module, "Model", None)
        if model_cls is None or not hasattr(model_cls, "get_input_embeddings"):
            continue
        _patch_qwen_video_tensor(model_cls)


def _qwen3_visual_window(
    visual_pos_masks,
    visual_state,
    visual_positions,
    *,
    mask_offsets,
    position_widths=None,
    window,
):
    """Restore flattened Qwen3 features for one compact-state window; positions use the coordinates of the full packed
    mask row, where a shorter live mask is a slice of it and a whole-row mask starts at zero."""

    batch_size = int(visual_pos_masks.shape[0])
    mask_offsets = tuple(int(offset) for offset in mask_offsets)
    if position_widths is None:
        position_widths = (int(visual_pos_masks.shape[-1]),) * batch_size
    else:
        position_widths = tuple(int(width) for width in position_widths)
    if len(mask_offsets) == 1 and batch_size > 1:
        mask_offsets *= batch_size
    if len(position_widths) == 1 and batch_size > 1:
        position_widths *= batch_size
    if len(mask_offsets) != batch_size or len(position_widths) != batch_size:
        raise ValueError("Qwen3 visual state does not match the cache batch")

    window_masks = []
    feature_slices = [[] for _ in range(visual_state.shape[2])]
    for row, (mask_start, position_width) in enumerate(
        zip(mask_offsets, position_widths)
    ):
        whole_row = visual_pos_masks.shape[-1] == window
        if whole_row:
            active_mask = visual_pos_masks[row]
        else:
            row_mask = visual_pos_masks[row]
            active_mask = row_mask[mask_start : mask_start + window]
            if active_mask.shape[0] < window:
                active_mask = mx.concatenate(
                    [
                        active_mask,
                        mx.zeros(
                            (window - active_mask.shape[0],),
                            dtype=row_mask.dtype,
                        ),
                    ]
                )
        window_masks.append(active_mask[None, :])

        row_positions = visual_positions[row]
        if whole_row and visual_pos_masks.shape[-1] >= position_width:
            # The whole mask row is consumed, so the feature window spans the whole row too; a non-zero cache offset
            # there belongs to an earlier prompt, not this mask.
            feature_start, feature_stop = 0, int(visual_pos_masks.shape[-1])
        else:
            feature_start = max(0, mask_start)
            feature_stop = max(0, feature_start + window)
        feature_before = int(
            ((row_positions >= 0) & (row_positions < feature_start)).sum().item()
        )
        feature_count = int(
            (
                (row_positions >= feature_start)
                & (row_positions < feature_stop)
            ).sum().item()
        )
        selected = visual_state[row][
            feature_before : feature_before + feature_count
        ]
        for layer in range(visual_state.shape[2]):
            feature_slices[layer].append(selected[:, layer, :])

    return mx.concatenate(window_masks, axis=0), [
        mx.concatenate(parts, axis=0)
        for parts in feature_slices
    ]


def _qwen3_cache_offsets(cache, batch_size):
    """Return unpadded and padded prompt progress for each cache row."""

    if not cache or cache[0] is None:
        zeros = (0,) * batch_size
        return zeros, zeros
    cache_entry = cache[0]

    def row_values(value):
        if hasattr(value, "ndim"):
            if value.ndim > 0:
                return tuple(int(item) for item in value.reshape((-1,)).tolist())
            value = value.item()
        return (int(value),) * batch_size

    offsets = row_values(getattr(cache_entry, "offset", 0))
    # why: some cache classes declare `left_padding` as None rather than omitting it.
    left_padding = getattr(cache_entry, "left_padding", None)
    left_padding = row_values(0 if left_padding is None else left_padding)
    if len(offsets) != batch_size or len(left_padding) != batch_size:
        return offsets, offsets
    mask_offsets = tuple(
        max(0, offset + padding)
        for offset, padding in zip(offsets, left_padding)
    )
    return offsets, mask_offsets


def _pack_qwen3_visual_state(visual_pos_masks, deepstack_visual_embeds):
    """Pack flattened Qwen3 features by row without scaling to prompt length."""

    if (
        deepstack_visual_embeds is None
        or isinstance(deepstack_visual_embeds, mx.array)
    ):
        return deepstack_visual_embeds, None
    if not deepstack_visual_embeds:
        return deepstack_visual_embeds, None

    counts = [
        int(visual_pos_masks[row].sum().item())
        for row in range(visual_pos_masks.shape[0])
    ]
    max_count = max(counts, default=0)
    positions = []
    packed_rows = []
    feature_start = 0
    for row, count in enumerate(counts):
        prompt_positions = mx.arange(
            visual_pos_masks.shape[1],
            dtype=mx.int32,
        )
        position_keys = mx.where(
            visual_pos_masks[row],
            prompt_positions,
            visual_pos_masks.shape[1],
        )
        row_positions = prompt_positions[mx.argsort(position_keys)[:count]]
        if count < max_count:
            row_positions = mx.concatenate(
                [
                    row_positions,
                    mx.full((max_count - count,), -1, dtype=mx.int32),
                ]
            )
        positions.append(row_positions[None, :])

        row_layers = []
        for embeds in deepstack_visual_embeds:
            row_embeds = embeds[feature_start : feature_start + count]
            if count < max_count:
                row_embeds = mx.concatenate(
                    [
                        row_embeds,
                        mx.zeros(
                            (max_count - count, embeds.shape[-1]),
                            dtype=embeds.dtype,
                        ),
                    ],
                    axis=0,
                )
            row_layers.append(row_embeds)
        packed_rows.append(mx.stack(row_layers, axis=1)[None, ...])
        feature_start += count

    return (
        mx.concatenate(packed_rows, axis=0),
        mx.concatenate(positions, axis=0),
    )


def _attach_qwen3_visual_state(features, visual_state, visual_positions):
    """Carry compact Qwen3 state through mlx-vlm's generic prompt kwargs."""

    original_to_dict = features.to_dict

    @wraps(original_to_dict)
    def to_dict():
        values = original_to_dict()
        values[_QWEN3_VISUAL_STATE_KEY] = visual_state
        values[_QWEN3_VISUAL_POSITIONS_KEY] = visual_positions
        values[_QWEN3_VISUAL_WIDTH_KEY] = mx.full(
            (visual_positions.shape[0],),
            int(features.visual_pos_masks.shape[-1]),
            dtype=mx.int32,
        )
        return values

    features.deepstack_visual_embeds = None
    features.to_dict = to_dict
    return features


def _pad_qwen3_prompt_rows(prompt_kwargs_list):
    """Equalize compact visual widths before generic batch concatenation."""

    template = next(
        (
            kwargs
            for kwargs in prompt_kwargs_list
            if kwargs
            and kwargs.get(_QWEN3_VISUAL_STATE_KEY) is not None
            and kwargs.get(_QWEN3_VISUAL_POSITIONS_KEY) is not None
            and kwargs.get("visual_pos_masks") is not None
        ),
        None,
    )
    if template is None:
        return prompt_kwargs_list

    # A row still on mlx-vlm's native deepstack keys owns real features, so synthesizing an empty compact state would
    # replace them with zeros; leave the batch unchanged.
    if any(
        kwargs
        and kwargs.get(_QWEN3_VISUAL_STATE_KEY) is None
        and kwargs.get("deepstack_visual_embeds") is not None
        for kwargs in prompt_kwargs_list
    ):
        return prompt_kwargs_list

    feature_widths = []
    for kwargs in prompt_kwargs_list:
        if not kwargs:
            continue
        state = kwargs.get(_QWEN3_VISUAL_STATE_KEY)
        if state is not None:
            feature_widths.append(state.shape[1])
        elif (
            kwargs.get(_QWEN3_VISUAL_POSITIONS_KEY) is None
            and kwargs.get("visual_pos_masks") is not None
        ):
            feature_widths.extend(kwargs["visual_pos_masks"].sum(axis=1).tolist())
    max_features = max(feature_widths, default=0)
    if not max_features:
        return prompt_kwargs_list

    padded_rows = [dict(kwargs) if kwargs else kwargs for kwargs in prompt_kwargs_list]
    for kwargs in padded_rows:
        if not kwargs:
            continue
        if kwargs.get(_QWEN3_VISUAL_STATE_KEY) is None:
            if kwargs.get(_QWEN3_VISUAL_POSITIONS_KEY) is not None:
                continue
            inputs_embeds = kwargs.get("inputs_embeds")
            if inputs_embeds is None:
                continue
            state = template[_QWEN3_VISUAL_STATE_KEY]
            visual_mask = template["visual_pos_masks"]
            if kwargs.get("visual_pos_masks") is None:
                kwargs["visual_pos_masks"] = mx.zeros(
                    inputs_embeds.shape[:2],
                    dtype=visual_mask.dtype,
                )
            visual_mask = kwargs["visual_pos_masks"]
            empty_layers = [
                mx.zeros(
                    (int(visual_mask.sum().item()), state.shape[-1]),
                    dtype=state.dtype,
                )
                for _ in range(state.shape[2])
            ]
            state, positions = _pack_qwen3_visual_state(
                visual_mask,
                empty_layers,
            )
            kwargs[_QWEN3_VISUAL_STATE_KEY] = state
            kwargs[_QWEN3_VISUAL_POSITIONS_KEY] = positions
        state = kwargs[_QWEN3_VISUAL_STATE_KEY]
        positions = kwargs[_QWEN3_VISUAL_POSITIONS_KEY]
        visual_mask = kwargs.get("visual_pos_masks")
        if (
            kwargs.get(_QWEN3_VISUAL_WIDTH_KEY) is None
            and visual_mask is not None
        ):
            kwargs[_QWEN3_VISUAL_WIDTH_KEY] = mx.full(
                (positions.shape[0],),
                int(visual_mask.shape[-1]),
                dtype=mx.int32,
            )
        pad = max_features - state.shape[1]
        if pad <= 0:
            continue
        kwargs[_QWEN3_VISUAL_STATE_KEY] = mx.pad(
            state,
            [(0, 0), (0, pad), (0, 0), (0, 0)],
        )
        kwargs[_QWEN3_VISUAL_POSITIONS_KEY] = mx.pad(
            positions,
            [(0, 0), (0, pad)],
            constant_values=-1,
        )
    return padded_rows


def _qwen3_prompt_merge_adapter(original):
    """Pad compact visual rows in mlx-vlm's cold prompt batching path."""

    if getattr(original, "_unsloth_qwen3_prompt_merge", False):
        return original

    @wraps(original)
    def patched(prompt_kwargs_list, input_ids):
        prompt_rows = _pad_qwen3_prompt_rows(prompt_kwargs_list)
        max_length = max((len(ids) for ids in input_ids), default=0)
        shifted_rows = prompt_rows
        for row, (kwargs, ids) in enumerate(zip(prompt_rows, input_ids)):
            positions = (
                kwargs.get(_QWEN3_VISUAL_POSITIONS_KEY)
                if kwargs
                else None
            )
            left_padding = max_length - len(ids)
            if positions is None or left_padding <= 0:
                continue
            if shifted_rows is prompt_rows:
                shifted_rows = list(prompt_rows)
            shifted = dict(kwargs)
            shifted[_QWEN3_VISUAL_POSITIONS_KEY] = mx.where(
                positions >= 0,
                positions + left_padding,
                positions,
            )
            shifted[_QWEN3_VISUAL_WIDTH_KEY] = mx.full(
                (positions.shape[0],),
                max_length,
                dtype=mx.int32,
            )
            shifted_rows[row] = shifted
        return original(shifted_rows, input_ids)

    patched._unsloth_qwen3_prompt_merge = True
    return patched


def _qwen3_mixed_prompt_batch_adapter(original):
    """Pad compact visual rows in mlx-vlm's APC prompt batching path."""

    if getattr(original, "_unsloth_qwen3_mixed_prompt_batch", False):
        return original

    @wraps(original)
    def patched(self, sequences, *args, **kwargs):
        prompt_rows = [sequence[3] for sequence in sequences]
        padded_rows = _pad_qwen3_prompt_rows(prompt_rows)
        if padded_rows is not prompt_rows:
            sequences = [
                (*sequence[:3], row_kwargs, *sequence[4:])
                for sequence, row_kwargs in zip(sequences, padded_rows)
            ]
        # mlx-vlm 0.7.12 also passes `picks=`.
        batch = original(self, sequences, *args, **kwargs)
        prompt_kwargs = getattr(batch, "_prompt_kwargs", None)
        if prompt_kwargs is not None:
            visual_mask = prompt_kwargs.get("visual_pos_masks")
            position_widths = prompt_kwargs.get(_QWEN3_VISUAL_WIDTH_KEY)
            if visual_mask is not None and position_widths is not None:
                prompt_kwargs[_QWEN3_VISUAL_WIDTH_KEY] = mx.full(
                    (int(visual_mask.shape[0]),),
                    int(visual_mask.shape[-1]),
                    dtype=position_widths.dtype,
                )
        return batch

    patched._unsloth_qwen3_mixed_prompt_batch = True
    return patched


def _qwen3_batch_embedding_adapter(original, replacement=None):
    """Expose flattened Qwen3 deepstack state in a compact row-owned format."""

    if getattr(original, "_unsloth_qwen3_batch_visual_state", False):
        return original

    @wraps(original)
    def patched(self, input_ids=None, pixel_values=None, **kwargs):
        training = getattr(self, "training", False)
        use_replacement = replacement is not None and (
            (training and kwargs.get("position_ids") is not None)
            or _collated_mixed_media(kwargs)
        )
        embedding_call = replacement if use_replacement else original
        features = embedding_call(self, input_ids, pixel_values, **kwargs)
        if training:
            return features
        visual_pos_masks = getattr(features, "visual_pos_masks", None)
        if visual_pos_masks is not None:
            visual_state, visual_positions = _pack_qwen3_visual_state(
                visual_pos_masks,
                getattr(features, "deepstack_visual_embeds", None),
            )
            if visual_positions is not None:
                features = _attach_qwen3_visual_state(
                    features,
                    visual_state,
                    visual_positions,
                )
        return features

    patched._unsloth_static_vlm_metadata = (
        ("image_grid_thw", "video_grid_thw") if replacement is not None else ()
    )
    patched._unsloth_static_metadata_with_positions = True
    patched._unsloth_qwen3_batch_visual_state = True
    return patched


def _qwen3_visual_state_adapter(original):
    """Align Qwen3 mask/deepstack side channels before the language call."""

    if getattr(original, "_unsloth_qwen3_visual_state", False):
        return original

    @wraps(original)
    def patched(
        self,
        inputs,
        inputs_embeds=None,
        mask=None,
        cache=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        **kwargs,
    ):
        if visual_pos_masks is not None:
            compact_state = kwargs.pop(_QWEN3_VISUAL_STATE_KEY, None)
            visual_positions = kwargs.pop(_QWEN3_VISUAL_POSITIONS_KEY, None)
            position_widths = kwargs.pop(_QWEN3_VISUAL_WIDTH_KEY, None)
            if compact_state is not None and visual_positions is not None:
                _unpadded_offsets, mask_offsets = _qwen3_cache_offsets(
                    cache,
                    int(visual_pos_masks.shape[0]),
                )
                visual_pos_masks, deepstack_visual_embeds = _qwen3_visual_window(
                    visual_pos_masks,
                    compact_state,
                    visual_positions,
                    mask_offsets=mask_offsets,
                    position_widths=position_widths,
                    window=int(inputs.shape[1]),
                )
                kwargs.pop("n_to_process", None)

        return original(
            self,
            inputs,
            inputs_embeds=inputs_embeds,
            mask=mask,
            cache=cache,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )

    patched._unsloth_qwen3_visual_state = True
    return patched


def _add_visual_embeds(hidden_states, visual_pos_masks, visual_embeds):
    """Compile-safe additive merge for sparse visual embeddings."""

    import mlx.core as mx

    flat_mask = visual_pos_masks.reshape((-1,))
    hidden_shape = hidden_states.shape
    flat_visual = visual_embeds.reshape((-1, hidden_shape[-1]))
    feature_indices = mx.cumsum(flat_mask.astype(mx.int32)) - 1
    if flat_visual.shape[0] > 0:
        feature_indices = mx.minimum(
            mx.maximum(feature_indices, 0), flat_visual.shape[0] - 1
        )
        gathered = flat_visual[feature_indices]
    else:
        gathered = mx.zeros((flat_mask.shape[0], hidden_shape[-1]), dtype=hidden_states.dtype)

    gathered = mx.where(mx.expand_dims(flat_mask, axis=-1), gathered, 0)
    return hidden_states + gathered.reshape(hidden_shape)


def _downsample_square_tokens(x, downsample_ratio):
    """Downsample square token grids without leaving MLX array ops."""

    bs, hw, input_dim = x.shape
    h = w = int(hw**0.5)
    pad = (downsample_ratio - h % downsample_ratio) % downsample_ratio

    x = x.reshape(bs, h, w, input_dim)
    if pad > 0:
        x = mx.pad(x, [(0, 0), (0, pad), (0, pad), (0, 0)], constant_values=0)

    hp, wp = x.shape[1], x.shape[2]
    x = x.reshape(
        bs,
        hp // downsample_ratio,
        downsample_ratio,
        wp // downsample_ratio,
        downsample_ratio,
        input_dim,
    )
    x = x.transpose(0, 1, 3, 2, 4, 5)
    return x.reshape(bs, -1, input_dim * downsample_ratio * downsample_ratio)


def _install_qwen2_5_compile_patches():
    """Install compile-safe vision and embedding patches for Qwen2.5-VL."""

    try:
        module = importlib.import_module("mlx_vlm.models.qwen2_5_vl.qwen2_5_vl")
        vision_module = importlib.import_module("mlx_vlm.models.qwen2_5_vl.vision")
    except Exception:
        return

    InputEmbeddingsFeatures = module.InputEmbeddingsFeatures

    def patched_qwen2_rotary(self, seqlen):
        import mlx.core as mx

        seqlen = int(seqlen) if not hasattr(seqlen, "item") else int(seqlen.item())
        inv_freq = 1.0 / (
            self.theta ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        seq = mx.arange(seqlen, dtype=inv_freq.dtype)
        return mx.outer(seq, inv_freq)

    def patched_qwen2_attention(self, x, cu_seqlens, rotary_pos_emb=None):
        import mlx.core as mx

        seq_length = x.shape[0]
        qkv = (
            self.qkv(x).reshape(seq_length, 3, self.num_heads, -1).transpose(1, 0, 2, 3)
        )
        q, k, v = mx.split(qkv, 3)

        q = vision_module.apply_rotary_pos_emb_vision(mx.expand_dims(q, 0), rotary_pos_emb)[0]
        k = vision_module.apply_rotary_pos_emb_vision(mx.expand_dims(k, 0), rotary_pos_emb)[0]

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        split_indices = _split_points(cu_seqlens)
        splits = [mx.split(tensor, split_indices, axis=2) for tensor in (q, k, v)]

        outputs = []
        for q_chunk, k_chunk, v_chunk in zip(*splits):
            outputs.append(
                mx.fast.scaled_dot_product_attention(
                    q_chunk, k_chunk, v_chunk, scale=self.scale, mask=None
                )
            )

        output = mx.concatenate(outputs, axis=2)
        output = output.transpose(0, 2, 1, 3).reshape(seq_length, -1)
        return self.proj(output)

    def patched_qwen2_rot_pos_emb(self, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        pos_ids = []
        for t, h, w in grid_spec:
            hpos_ids = mx.expand_dims(mx.arange(h), 1)
            hpos_ids = mx.repeat(hpos_ids, w, axis=1)
            hpos_ids = hpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            hpos_ids = mx.transpose(hpos_ids, (0, 2, 1, 3)).flatten()

            wpos_ids = mx.expand_dims(mx.arange(w), 0)
            wpos_ids = mx.repeat(wpos_ids, h, axis=0)
            wpos_ids = wpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            wpos_ids = mx.transpose(wpos_ids, (0, 2, 1, 3)).flatten()
            stacked = mx.stack([hpos_ids, wpos_ids], axis=-1)
            pos_ids.append(mx.tile(stacked, (t, 1)))

        pos_ids = mx.concatenate(pos_ids, axis=0)
        max_grid_size = max(max(h, w) for _, h, w in grid_spec)
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb = rotary_pos_emb_full[pos_ids]
        return rotary_pos_emb.reshape(pos_ids.shape[0], -1)

    def patched_qwen2_get_window_index(self, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        window_index = []
        cu_window_seqlens = [0]
        window_index_id = 0
        window_size = self.window_size // self.spatial_merge_size // self.patch_size

        for grid_t, grid_h, grid_w in grid_spec:
            llm_grid_h = grid_h // self.spatial_merge_size
            llm_grid_w = grid_w // self.spatial_merge_size
            index = np.arange(grid_t * llm_grid_h * llm_grid_w, dtype=np.int32).reshape(
                grid_t, llm_grid_h, llm_grid_w
            )
            pad_h = (window_size - llm_grid_h % window_size) % window_size
            pad_w = (window_size - llm_grid_w % window_size) % window_size
            num_windows_h = (llm_grid_h + pad_h) // window_size
            num_windows_w = (llm_grid_w + pad_w) // window_size

            index_padded = np.pad(
                index,
                ((0, 0), (0, pad_h), (0, pad_w)),
                mode="constant",
                constant_values=-100,
            )
            index_padded = index_padded.reshape(
                grid_t, num_windows_h, window_size, num_windows_w, window_size
            ).transpose(0, 1, 3, 2, 4).reshape(
                grid_t, num_windows_h * num_windows_w, window_size, window_size
            )

            seqlens = (index_padded != -100).sum(axis=(2, 3)).reshape(-1)
            flat_index = index_padded.reshape(-1)
            index_new = flat_index[flat_index != -100]
            window_index.append(index_new + window_index_id)
            cu_window_seqlens.extend(
                (np.cumsum(seqlens) * self.spatial_merge_unit + cu_window_seqlens[-1]).tolist()
            )
            window_index_id += int(grid_t * llm_grid_h * llm_grid_w)

        deduped = []
        seen = set()
        for value in cu_window_seqlens:
            value = int(value)
            if value not in seen:
                seen.add(value)
                deduped.append(value)
        return mx.array(np.concatenate(window_index), dtype=mx.int32), tuple(deduped)

    def patched_qwen2_vision_call(self, hidden_states, grid_thw, output_hidden_states=None):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_spec)
        window_index, cu_window_seqlens = self.get_window_index(grid_spec)

        seq_len, _ = hidden_states.shape
        hidden_states = hidden_states.reshape(
            seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
        )
        hidden_states = hidden_states[window_index, :, :].reshape(seq_len, -1)

        rotary_pos_emb = rotary_pos_emb.reshape(
            seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
        )
        rotary_pos_emb = rotary_pos_emb[window_index, :, :].reshape(seq_len, -1)

        cu_seqlens = _build_cu_seqlens(grid_spec)
        encoder_states = (hidden_states,) if output_hidden_states else None

        for layer_num, blk in enumerate(self.blocks):
            cu_seqlens_now = (
                cu_seqlens if layer_num in self.fullatt_block_indexes else cu_window_seqlens
            )
            hidden_states = blk(
                hidden_states, cu_seqlens=cu_seqlens_now, rotary_pos_emb=rotary_pos_emb
            )
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)

        hidden_states = self.merger(hidden_states)
        reverse_indices = mx.argsort(window_index, axis=0)
        hidden_states = hidden_states[reverse_indices, :]
        return hidden_states

    def patched_qwen2_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        if pixel_values is None:
            pixel_values = kwargs.get("pixel_values_videos", None)
        image_grid_thw = kwargs.get("image_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        explicit_position_ids = kwargs.get("position_ids", None)
        grid_thw = image_grid_thw if image_grid_thw is not None else video_grid_thw

        if pixel_values is None:
            self.language_model._position_ids = None
            self.language_model._rope_deltas = None
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        pixel_values = pixel_values.astype(dtype)
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        cached = kwargs.get("cached_image_features", None)
        hidden_states = _encode_media_streams(
            lambda pixels, grid: self.vision_tower(pixels, grid, output_hidden_states=False),
            pixel_values, kwargs, input_ids, self.config.image_token_id, self.config.video_token_id,
        )
        if hidden_states is None:
            hidden_states = (
                cached
                if cached is not None
                else self.vision_tower(pixel_values, grid_thw, output_hidden_states=False)
            )
        final_inputs_embeds = self.merge_input_ids_with_image_features(
            self.config.image_token_id,
            self.config.video_token_id,
            hidden_states,
            inputs_embeds,
            input_ids,
        )

        position_ids = explicit_position_ids
        self.language_model._position_ids = position_ids
        self.language_model._rope_deltas = None

        features = InputEmbeddingsFeatures(inputs_embeds=final_inputs_embeds)
        return _attach_position_ids(features, position_ids)

    _patch_method(vision_module.VisionRotaryEmbedding, "__call__", patched_qwen2_rotary)
    _patch_method(vision_module.Attention, "__call__", patched_qwen2_attention)
    _patch_method(vision_module.VisionModel, "rot_pos_emb", patched_qwen2_rot_pos_emb)
    _patch_method(vision_module.VisionModel, "get_window_index", patched_qwen2_get_window_index)
    _patch_method(vision_module.VisionModel, "__call__", patched_qwen2_vision_call)
    _patch_explicit_position_embeddings(module.Model, patched_qwen2_get_input_embeddings)
    _PATCHED_ARCHES.add("qwen2_5_vl")
    _MIXED_MEDIA_EMBEDDERS.add(module.Model.get_input_embeddings)


def _install_qwen2_compile_patches():
    """Install compile-safe vision and embedding patches for Qwen2-VL."""

    try:
        module = importlib.import_module("mlx_vlm.models.qwen2_vl.qwen2_vl")
        vision_module = importlib.import_module("mlx_vlm.models.qwen2_vl.vision")
    except Exception:
        return

    InputEmbeddingsFeatures = module.InputEmbeddingsFeatures

    def patched_qwen2_rotary(self, seqlen):
        import mlx.core as mx

        seqlen = int(seqlen) if not hasattr(seqlen, "item") else int(seqlen.item())
        inv_freq = 1.0 / (
            self.theta ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        seq = mx.arange(seqlen, dtype=inv_freq.dtype)
        return mx.outer(seq, inv_freq)

    def patched_qwen2_attention(self, x, cu_seqlens, rotary_pos_emb=None):
        import mlx.core as mx

        seq_length = x.shape[0]
        qkv = (
            self.qkv(x).reshape(seq_length, 3, self.num_heads, -1).transpose(1, 0, 2, 3)
        )
        q, k, v = mx.split(qkv, 3)

        q = vision_module.apply_rotary_pos_emb_vision(mx.expand_dims(q, 0), rotary_pos_emb)[0]
        k = vision_module.apply_rotary_pos_emb_vision(mx.expand_dims(k, 0), rotary_pos_emb)[0]

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        split_indices = _split_points(cu_seqlens)
        splits = [mx.split(tensor, split_indices, axis=2) for tensor in (q, k, v)]

        outputs = []
        for q_chunk, k_chunk, v_chunk in zip(*splits):
            outputs.append(
                mx.fast.scaled_dot_product_attention(
                    q_chunk, k_chunk, v_chunk, scale=self.scale, mask=None
                )
            )

        output = mx.concatenate(outputs, axis=2)
        output = output.transpose(0, 2, 1, 3).reshape(seq_length, -1)
        return self.proj(output)

    def patched_qwen2_rot_pos_emb(self, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        pos_ids = []

        for t, h, w in grid_spec:
            h, w = int(h), int(w)
            hpos_ids = mx.expand_dims(mx.arange(h), 1)
            hpos_ids = mx.repeat(hpos_ids, w, axis=1)
            hpos_ids = hpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            hpos_ids = mx.transpose(hpos_ids, (0, 2, 1, 3)).flatten()

            wpos_ids = mx.expand_dims(mx.arange(w), 0)
            wpos_ids = mx.repeat(wpos_ids, h, axis=0)
            wpos_ids = wpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            wpos_ids = mx.transpose(wpos_ids, (0, 2, 1, 3)).flatten()

            stacked_pos_ids = mx.stack([hpos_ids, wpos_ids], axis=-1)
            pos_ids.append(mx.tile(stacked_pos_ids, (int(t), 1)))

        pos_ids = mx.concatenate(pos_ids, axis=0)
        max_grid_size = max(max(int(h), int(w)) for _, h, w in grid_spec)
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb_full = rotary_pos_emb_full[pos_ids]
        return rotary_pos_emb_full.reshape(pos_ids.shape[0], -1)

    def patched_qwen2_vision_call(self, hidden_states, grid_thw, output_hidden_states=None):

        grid_spec = _grid_to_tuple(grid_thw)
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_spec)
        cu_seqlens = _build_cu_seqlens(grid_spec)

        encoder_states = (hidden_states,) if output_hidden_states else None
        for blk in self.blocks:
            hidden_states = blk(
                hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb
            )
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)

        return self.merger(hidden_states)

    def patched_qwen2_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        if pixel_values is None:
            pixel_values = kwargs.get("pixel_values_videos", None)
        image_grid_thw = kwargs.get("image_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        explicit_position_ids = kwargs.get("position_ids", None)
        grid_thw = image_grid_thw if image_grid_thw is not None else video_grid_thw

        if pixel_values is None:
            self.language_model._position_ids = None
            self.language_model._rope_deltas = None
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        pixel_values = pixel_values.astype(dtype)
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        cached = kwargs.get("cached_image_features", None)
        hidden_states = _encode_media_streams(
            lambda pixels, grid: self.vision_tower(pixels, grid, output_hidden_states=False),
            pixel_values, kwargs, input_ids, self.config.image_token_id, self.config.video_token_id,
        )
        if hidden_states is None:
            hidden_states = (
                cached
                if cached is not None
                else self.vision_tower(pixel_values, grid_thw, output_hidden_states=False)
            )
        final_inputs_embeds = self.merge_input_ids_with_image_features(
            self.config.image_token_id,
            self.config.video_token_id,
            hidden_states,
            inputs_embeds,
            input_ids,
        )

        position_ids = explicit_position_ids
        self.language_model._position_ids = position_ids
        self.language_model._rope_deltas = None

        features = InputEmbeddingsFeatures(inputs_embeds=final_inputs_embeds)
        return _attach_position_ids(features, position_ids)

    _patch_method(vision_module.VisionRotaryEmbedding, "__call__", patched_qwen2_rotary)
    _patch_method(vision_module.Attention, "__call__", patched_qwen2_attention)
    _patch_method(vision_module.VisionModel, "rot_pos_emb", patched_qwen2_rot_pos_emb)
    _patch_method(vision_module.VisionModel, "__call__", patched_qwen2_vision_call)
    _patch_explicit_position_embeddings(module.Model, patched_qwen2_get_input_embeddings)
    _PATCHED_ARCHES.add("qwen2_vl")
    _MIXED_MEDIA_EMBEDDERS.add(module.Model.get_input_embeddings)


def _install_qwen3_family_compile_patches():
    """Install shared compile patches for the Qwen3 VL family."""

    try:
        module = importlib.import_module("mlx_vlm.models.qwen3_vl.qwen3_vl")
        vision_module = importlib.import_module("mlx_vlm.models.qwen3_vl.vision")
        qwen35_module = importlib.import_module("mlx_vlm.models.qwen3_5.qwen3_5")
    except Exception:
        return
    try:
        qwen3moe_module = importlib.import_module("mlx_vlm.models.qwen3_vl_moe.qwen3_vl_moe")
        qwen3moe_vision_module = importlib.import_module("mlx_vlm.models.qwen3_vl_moe.vision")
        qwen3moe_language_module = importlib.import_module("mlx_vlm.models.qwen3_vl_moe.language")
    except Exception:
        qwen3moe_module = None
        qwen3moe_vision_module = None
        qwen3moe_language_module = None
    omni_module = _try_import_module("mlx_vlm.models.qwen3_omni_moe.qwen3_omni_moe")
    omni_thinker_module = _try_import_module("mlx_vlm.models.qwen3_omni_moe.thinker")
    omni_vision_module = _try_import_module("mlx_vlm.models.qwen3_omni_moe.vision")
    omni_language_module = _try_import_module("mlx_vlm.models.qwen3_omni_moe.language")

    for generate_name in ("mlx_vlm.generate", "mlx_vlm.generate.ar"):
        try:
            generate_module = importlib.import_module(generate_name)
        except Exception:
            continue
        generate_module._merge_prefill_prompt_kwargs = _qwen3_prompt_merge_adapter(
            generate_module._merge_prefill_prompt_kwargs
        )
        batch_generator = generate_module.BatchGenerator
        _patch_method(
            batch_generator,
            "_build_mixed_prompt_batch",
            _qwen3_mixed_prompt_batch_adapter(batch_generator._build_mixed_prompt_batch),
        )

    def merge_qwen3(image_features, inputs_embeds, input_ids, image_token_index, video_token_index):
        import mlx.core as mx

        outputs, mask = _merge_special_token_features(
            image_token_index,
            video_token_index,
            image_features,
            inputs_embeds,
            input_ids,
        )
        mask = mask.astype(mx.bool_)
        mask = mx.broadcast_to(mask, inputs_embeds.shape)
        return outputs, mask

    def patched_qwen3_attention(self, x, cu_seqlens, rotary_pos_emb=None):
        import mlx.core as mx

        seq_length = x.shape[0]
        qkv = (
            self.qkv(x).reshape(seq_length, 3, self.num_heads, -1).transpose(1, 0, 2, 3)
        )
        q, k, v = mx.split(qkv, 3)

        q = _qwen3_vision_rotary_fp32(q, rotary_pos_emb)
        k = _qwen3_vision_rotary_fp32(k, rotary_pos_emb)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        split_indices = _split_points(cu_seqlens)
        splits = [mx.split(tensor, split_indices, axis=2) for tensor in (q, k, v)]

        from .utils import fused_vision_attention

        attn_outputs = []
        for q_chunk, k_chunk, v_chunk in zip(*splits):
            out = fused_vision_attention(q_chunk, k_chunk, v_chunk, scale=self.scale)
            if out is not None:
                attn_outputs.append(out)
                continue
            # Not routed (8 or fewer patches, an fp32 tower, another head dim, off the GPU, or the kill switch): fp32 scores.
            scores = (
                q_chunk.astype(mx.float32)
                @ mx.swapaxes(k_chunk.astype(mx.float32), -1, -2)
            ) * self.scale
            probs = mx.softmax(scores, axis=-1).astype(q_chunk.dtype)
            attn_outputs.append(
                probs @ v_chunk
            )

        output = mx.concatenate(attn_outputs, axis=2)
        output = output.transpose(0, 2, 1, 3).reshape(seq_length, -1)
        return self.proj(output)

    def _qwen3_vision_rotary_fp32(tensor, freqs):
        """Match Transformers Qwen3-VL rotary: fp32 math, cast back."""
        import mlx.core as mx

        orig_dtype = tensor.dtype
        tensor_f = tensor.astype(mx.float32)
        freqs_f = freqs.astype(mx.float32)
        cos = mx.cos(freqs_f)
        sin = mx.sin(freqs_f)

        cos = mx.expand_dims(cos, axis=1)
        cos = mx.tile(cos, (1, 1, 2))
        sin = mx.expand_dims(sin, axis=1)
        sin = mx.tile(sin, (1, 1, 2))

        rotated = (tensor_f * cos) + (vision_module.rotate_half(tensor_f) * sin)
        return rotated.astype(orig_dtype)

    def _qwen3_torch_like_layer_norm(norm, x):
        """Match PyTorch bf16 LayerNorm: fp32 stats/affine, cast result back.

        Honors the module-level `_QWEN3_VISION_NORM_CAST_OUTPUT` flag (set
        from MLXTrainingConfig.cast_norm_output_to_input_dtype); when
        disabled the fp32 result is returned without recasting.
        """
        import mlx.core as mx

        source_dtype = x.dtype
        x_f = x.astype(mx.float32)
        mean = mx.mean(x_f, axis=-1, keepdims=True)
        centered = x_f - mean
        var = mx.mean(centered * centered, axis=-1, keepdims=True)
        y = centered * mx.rsqrt(var + norm.eps)
        weight = getattr(norm, "weight", None)
        if weight is not None:
            y = y * weight.astype(mx.float32)
        bias = getattr(norm, "bias", None)
        if bias is not None:
            y = y + bias.astype(mx.float32)
        if _QWEN3_VISION_NORM_CAST_OUTPUT:
            return y.astype(source_dtype)
        return y

    def patched_qwen3_vision_block_call(self, hidden_states, cu_seqlens, rotary_pos_emb):
        import mlx.core as mx
        residual_dtype = hidden_states.dtype
        attn_output = self.attn(
            _qwen3_torch_like_layer_norm(self.norm1, hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
        )
        hidden_states = (hidden_states + attn_output.astype(residual_dtype)).astype(residual_dtype)
        # Vision MLP linear_fc1 (up-projection) overflows fp16: its output magnitude
        # exceeds 65504 for some inputs, so downcasting to fp16 saturates to inf and
        # cascades to NaN in the backward. Keep the MLP path in fp32 when activation
        # dtype is fp16; only cast back at the residual add. bf16/fp32 have enough
        # range to avoid the saturation, so they keep the original (cheaper) path.
        # This affects M1/M2 Macs (no native bf16 -> MLX defaults to fp16).
        mlp_norm_out = _qwen3_torch_like_layer_norm(self.norm2, hidden_states)
        if residual_dtype == mx.float16:
            mlp_output = self.mlp(mlp_norm_out.astype(mx.float32))
        else:
            mlp_output = self.mlp(mlp_norm_out)
        hidden_states = (hidden_states + mlp_output.astype(residual_dtype)).astype(residual_dtype)
        return hidden_states

    def patched_qwen3_rot_pos_emb(self, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        merge_size = self.spatial_merge_size
        max_hw = max(max(int(h), int(w)) for _, h, w in grid_spec)
        freq_table = self.rotary_pos_emb(max_hw)
        pos_ids = []

        for num_frames, height, width in grid_spec:
            merged_h = int(height) // merge_size
            merged_w = int(width) // merge_size
            block_rows = mx.arange(merged_h)
            block_cols = mx.arange(merged_w)
            intra_row = mx.arange(merge_size)
            intra_col = mx.arange(merge_size)

            row_idx = (
                block_rows[:, None, None, None] * merge_size
                + intra_row[None, None, :, None]
            )
            col_idx = (
                block_cols[None, :, None, None] * merge_size
                + intra_col[None, None, None, :]
            )
            row_idx = mx.broadcast_to(
                row_idx, (merged_h, merged_w, merge_size, merge_size)
            ).reshape(-1)
            col_idx = mx.broadcast_to(
                col_idx, (merged_h, merged_w, merge_size, merge_size)
            ).reshape(-1)
            coords = mx.stack([row_idx, col_idx], axis=-1)
            if int(num_frames) > 1:
                coords = mx.tile(coords, (int(num_frames), 1))
            pos_ids.append(coords)

        pos_ids = mx.concatenate(pos_ids, axis=0)
        h_embeddings = freq_table[pos_ids[:, 0]]
        w_embeddings = freq_table[pos_ids[:, 1]]
        return mx.concatenate([h_embeddings, w_embeddings], axis=-1)

    def patched_qwen3_fast_pos_embed_interpolate(self, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]

        for t, h, w in grid_spec:
            h_idxs = mx.linspace(0, self.num_grid_per_side - 1, int(h))
            w_idxs = mx.linspace(0, self.num_grid_per_side - 1, int(w))

            h_floor = h_idxs.astype(mx.int32)
            w_floor = w_idxs.astype(mx.int32)
            h_ceil = mx.minimum(h_floor + 1, self.num_grid_per_side - 1)
            w_ceil = mx.minimum(w_floor + 1, self.num_grid_per_side - 1)

            dh = h_idxs - h_floor.astype(mx.float32)
            dw = w_idxs - w_floor.astype(mx.float32)
            base_h = h_floor * self.num_grid_per_side
            base_h_ceil = h_ceil * self.num_grid_per_side

            indices = [
                (base_h[:, None] + w_floor[None, :]).flatten(),
                (base_h[:, None] + w_ceil[None, :]).flatten(),
                (base_h_ceil[:, None] + w_floor[None, :]).flatten(),
                (base_h_ceil[:, None] + w_ceil[None, :]).flatten(),
            ]
            weights = [
                ((1 - dh)[:, None] * (1 - dw)[None, :]).flatten(),
                ((1 - dh)[:, None] * dw[None, :]).flatten(),
                (dh[:, None] * (1 - dw)[None, :]).flatten(),
                (dh[:, None] * dw[None, :]).flatten(),
            ]
            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())

        idx_tensor = mx.array(idx_list, dtype=mx.int32)
        # A quantized pos_embed's weight is packed uint32; interpolate in the rows' dtype.
        pos_embeds = self.pos_embed(idx_tensor)
        weight_tensor = mx.array(weight_list, dtype=pos_embeds.dtype)
        pos_embeds = pos_embeds * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        split_sizes = [int(h * w) for _, h, w in grid_spec]
        if len(split_sizes) > 1:
            split_indices = list(accumulate(split_sizes[:-1]))
            patch_pos_embeds_split = mx.split(patch_pos_embeds, split_indices, axis=0)
        else:
            patch_pos_embeds_split = [patch_pos_embeds]

        patch_pos_embeds_permute = []
        merge_size = self.config.spatial_merge_size
        for pos_embed, (t, h, w) in zip(patch_pos_embeds_split, grid_spec):
            feature_dim = pos_embed.shape[-1]
            pos_embed = mx.tile(pos_embed, (int(t), 1))
            pos_embed = pos_embed.reshape(int(t), int(h), int(w), feature_dim)
            pos_embed = (
                pos_embed.reshape(
                    int(t),
                    int(h) // merge_size,
                    merge_size,
                    int(w) // merge_size,
                    merge_size,
                    feature_dim,
                )
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(-1, feature_dim)
            )
            patch_pos_embeds_permute.append(pos_embed)

        return mx.concatenate(patch_pos_embeds_permute)

    def patched_qwen3_vision_call(self, hidden_states, grid_thw, **kwargs):

        grid_spec = _grid_to_tuple(grid_thw)
        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = self.fast_pos_embed_interpolate(grid_spec)
        hidden_states = hidden_states + pos_embeds
        rotary_pos_emb = self.rot_pos_emb(grid_spec)

        seq_len = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        cu_seqlens = _build_cu_seqlens(grid_spec)

        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb=rotary_pos_emb,
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[
                    self.deepstack_visual_indexes.index(layer_num)
                ](hidden_states)
                deepstack_feature_lists.append(deepstack_feature)

        hidden_states = self.merger(hidden_states)
        return hidden_states, deepstack_feature_lists

    def patched_qwen3_deepstack(self, hidden_states, visual_pos_masks, visual_embeds):
        return _add_visual_embeds(hidden_states, visual_pos_masks, visual_embeds)

    def patched_qwen3_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        if pixel_values is None:
            pixel_values = kwargs.get("pixel_values_videos", None)
        image_grid_thw = kwargs.get("image_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        mask = kwargs.get("mask", None)
        explicit_position_ids = kwargs.get("position_ids", None)
        grid_thw = image_grid_thw if image_grid_thw is not None else video_grid_thw

        if pixel_values is None:
            self.language_model._position_ids = None
            self.language_model._rope_deltas = None
            return module.InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        pixel_values = pixel_values.astype(dtype)
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)

        cached = kwargs.get("cached_image_features", None)
        streams = _encode_media_streams(
            self.vision_tower, pixel_values, kwargs, input_ids,
            self.config.image_token_index, self.config.video_token_index,
        )
        if streams is not None:
            hidden_states, deepstack_image_embeds = streams
        elif cached is not None:
            hidden_states = cached
            deepstack_image_embeds = None
        else:
            hidden_states, deepstack_image_embeds = self.vision_tower(pixel_values, grid_thw)

        inputs_embeds, image_mask = self.merge_input_ids_with_image_features(
            hidden_states,
            inputs_embeds,
            input_ids,
            self.config.image_token_index,
            self.config.video_token_index,
        )

        position_ids = explicit_position_ids
        if position_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
            position_ids, rope_deltas = self.language_model.get_rope_index(
                input_ids, image_grid_thw, video_grid_thw, mask
            )
            self.language_model._position_ids = position_ids
            self.language_model._rope_deltas = rope_deltas

        features = module.InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds,
            visual_pos_masks=image_mask[..., 0],
            deepstack_visual_embeds=deepstack_image_embeds,
        )
        return _attach_position_ids(features, position_ids)

    def patched_qwen35_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        if pixel_values is None:
            pixel_values = kwargs.get("pixel_values_videos", None)
        image_grid_thw = kwargs.get("image_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        mask = kwargs.get("mask", None)
        explicit_position_ids = kwargs.get("position_ids", None)
        grid_thw = image_grid_thw if image_grid_thw is not None else video_grid_thw

        if pixel_values is None:
            self.language_model._position_ids = None
            self.language_model._rope_deltas = None
            return qwen35_module.InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        pixel_values = pixel_values.astype(dtype)
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)

        cached = kwargs.get("cached_image_features", None)
        hidden_states = _encode_media_streams(
            lambda pixels, grid: self.vision_tower(pixels, grid)[0], pixel_values, kwargs, input_ids,
            self.config.image_token_index, self.config.video_token_index,
        )
        if hidden_states is None:
            hidden_states = cached if cached is not None else self.vision_tower(pixel_values, grid_thw)[0]
        inputs_embeds, _ = self.merge_input_ids_with_image_features(
            hidden_states,
            inputs_embeds,
            input_ids,
            self.config.image_token_index,
            self.config.video_token_index,
        )

        position_ids = explicit_position_ids
        if position_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
            position_ids, rope_deltas = self.language_model.get_rope_index(
                input_ids, image_grid_thw, video_grid_thw, mask
            )
            self.language_model._position_ids = position_ids
            self.language_model._rope_deltas = rope_deltas

        features = qwen35_module.InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)
        return _attach_position_ids(features, position_ids)

    module.masked_scatter = _masked_scatter_no_numpy
    _patch_staticmethod(module.Model, "merge_input_ids_with_image_features", merge_qwen3)
    _patch_staticmethod(qwen35_module.Model, "merge_input_ids_with_image_features", merge_qwen3)
    _patch_method(vision_module.Attention, "__call__", patched_qwen3_attention)
    _patch_method(vision_module.Qwen3VLMoEVisionBlock, "__call__", patched_qwen3_vision_block_call)
    _patch_method(vision_module.VisionModel, "rot_pos_emb", patched_qwen3_rot_pos_emb)
    _patch_method(vision_module.VisionModel, "fast_pos_embed_interpolate", patched_qwen3_fast_pos_embed_interpolate)
    _patch_method(vision_module.VisionModel, "__call__", patched_qwen3_vision_call)
    language_module = importlib.import_module("mlx_vlm.models.qwen3_vl.language")
    _patch_method(language_module.Qwen3VLModel, "_deepstack_process", patched_qwen3_deepstack)
    language_call = language_module.LanguageModel.__call__
    _patch_method(
        language_module.LanguageModel,
        "__call__",
        _qwen3_visual_state_adapter(language_call),
    )
    _patch_method(
        module.Model,
        "get_input_embeddings",
        _qwen3_batch_embedding_adapter(
            module.Model.get_input_embeddings,
            patched_qwen3_get_input_embeddings,
        ),
    )
    _patch_explicit_position_embeddings(qwen35_module.Model, patched_qwen35_get_input_embeddings)
    if qwen3moe_module is not None:
        qwen3moe_module.masked_scatter = _masked_scatter_no_numpy
        _patch_staticmethod(qwen3moe_module.Model, "merge_input_ids_with_image_features", merge_qwen3)
        _patch_method(qwen3moe_vision_module.Attention, "__call__", patched_qwen3_attention)
        _patch_method(qwen3moe_vision_module.Qwen3VLMoEVisionBlock, "__call__", patched_qwen3_vision_block_call)
        _patch_method(qwen3moe_vision_module.VisionModel, "rot_pos_emb", patched_qwen3_rot_pos_emb)
        _patch_method(qwen3moe_vision_module.VisionModel, "fast_pos_embed_interpolate", patched_qwen3_fast_pos_embed_interpolate)
        _patch_method(qwen3moe_vision_module.VisionModel, "__call__", patched_qwen3_vision_call)
        _patch_method(qwen3moe_language_module.Qwen3VLMoEModel, "_deepstack_process", patched_qwen3_deepstack)
        moe_language_call = qwen3moe_language_module.LanguageModel.__call__
        _patch_method(
            qwen3moe_language_module.LanguageModel,
            "__call__",
            _qwen3_visual_state_adapter(moe_language_call),
        )
        _patch_method(
            qwen3moe_module.Model,
            "get_input_embeddings",
            _qwen3_batch_embedding_adapter(
                qwen3moe_module.Model.get_input_embeddings,
                patched_qwen3_get_input_embeddings,
            ),
        )
        _PATCHED_ARCHES.add("qwen3_vl_moe")
        _MIXED_MEDIA_EMBEDDERS.add(qwen3moe_module.Model.get_input_embeddings)
    if None not in (omni_module, omni_thinker_module, omni_vision_module, omni_language_module):
        _install_qwen3_omni_compile_patches(
            omni_module,
            omni_thinker_module,
            omni_vision_module,
            omni_language_module,
            (
                patched_qwen3_attention,
                patched_qwen3_vision_block_call,
                patched_qwen3_rot_pos_emb,
                patched_qwen3_fast_pos_embed_interpolate,
                patched_qwen3_vision_call,
            ),
        )
    _PATCHED_ARCHES.update({"qwen3_vl", "qwen3_5", "qwen3_5_moe", "prism_hadamard_qwen35"})
    _MIXED_MEDIA_EMBEDDERS.update({module.Model.get_input_embeddings, qwen35_module.Model.get_input_embeddings})


def _install_qwen3_omni_compile_patches(
    module, thinker_module, vision_module, language_module, tower_patches
):
    """Bind the Qwen3 VL tower / deepstack patches to Qwen3-Omni's thinker modules."""

    import mlx.core as mx

    attention, block, rot_pos_emb, pos_embed_interpolate, vision_call = tower_patches

    backbone_cls = language_module.Qwen3VLMoEModel
    original_deepstack = backbone_cls._deepstack_process

    def patched_deepstack(self, hidden_states, visual_pos_masks, visual_embeds):
        # Upstream's embedder (inference, audio) scatters full-length residuals that a row gather would misplace, so the patch passes a tuple of row blocks.
        if not isinstance(visual_pos_masks, tuple):
            return original_deepstack(self, hidden_states, visual_pos_masks, visual_embeds)
        for mask, rows in zip(visual_pos_masks, visual_embeds):
            hidden_states = _add_visual_embeds(hidden_states, mask, rows)
        return hidden_states

    def patched_backbone_call(
        self,
        inputs,
        inputs_embeds=None,
        mask=None,
        cache=None,
        position_ids=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        output_hidden_states=False,
        output_hidden_state_idx=None,
    ):
        # Upstream's body minus its per-layer `mx.eval(h)`, which cannot run in a trace.
        h = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        if cache is None:
            cache = [None] * len(self.layers)
        if mask is None:
            mask = language_module.create_attention_mask(
                h, cache[0] if cache and cache[0] is not None else cache
            )

        all_hidden_states = [] if output_hidden_states else None
        selected_hidden_state = h if output_hidden_state_idx == 0 else None
        position_embeddings = None
        if (
            position_ids is not None
            and self.layers
            and not self.layers[0].self_attn.rotary_emb.fused_apply
        ):
            position_embeddings = self.layers[0].self_attn.rotary_emb(h, position_ids)

        levels = deepstack_visual_embeds
        if isinstance(levels, mx.array):
            # Upstream's embedder hands one array holding a level per column.
            levels = [levels[:, :, level] for level in range(levels.shape[2])]
        for layer_idx, (layer, c) in enumerate(zip(self.layers, cache)):
            if output_hidden_states:
                all_hidden_states.append(h)
            h = layer(h, mask, c, position_ids, position_embeddings)
            if levels is not None and layer_idx < len(levels):
                h = self._deepstack_process(h, visual_pos_masks, levels[layer_idx])
            if output_hidden_state_idx == layer_idx + 1:
                selected_hidden_state = h

        if output_hidden_states:
            all_hidden_states.append(h)
        h = self.norm(h)
        if output_hidden_states:
            return h, all_hidden_states
        if output_hidden_state_idx is not None:
            if selected_hidden_state is None:
                raise ValueError(
                    f"output_hidden_state_idx={output_hidden_state_idx} is out of range"
                )
            return h, selected_hidden_state
        return h

    original_backbone_call = backbone_cls.__call__

    @wraps(original_backbone_call)
    def training_backbone_call(self, *args, **kwargs):
        # The replacement embedder's list-form deepstack (mixed batches in eval too) only reads here.
        replaced = isinstance(kwargs.get("deepstack_visual_embeds"), list)
        call = patched_backbone_call if getattr(self, "training", False) or replaced else original_backbone_call
        return call(self, *args, **kwargs)

    def patched_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        # Audio trains eagerly through upstream, whose rope index wants array grids.
        if kwargs.get("input_features") is not None:
            for key in ("image_grid_thw", "video_grid_thw"):
                if isinstance(kwargs.get(key), tuple):
                    kwargs[key] = mx.array(kwargs[key], dtype=mx.int32)
            return original_get_input_embeddings(self, input_ids, pixel_values, **kwargs)

        thinker = self.thinker
        config = thinker.config
        image_grid_thw = kwargs.get("image_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        pixel_values_videos = kwargs.get("pixel_values_videos", None)
        inputs_embeds = thinker.language_model.model.embed_tokens(input_ids)
        dtype = thinker.vision_tower.patch_embed.proj.weight.dtype
        # Image and video positions are disjoint, so each deepstack add is independent.
        visual_masks, visual_levels = [], []

        for pixels, grid, token_id in (
            (pixel_values, image_grid_thw, config.image_token_id),
            (pixel_values_videos, video_grid_thw, config.video_token_id),
        ):
            if pixels is None:
                continue
            cached = kwargs.get("cached_image_features", None) if pixels is pixel_values else None
            if cached is not None:
                embeds, deepstack = cached, None
            else:
                embeds, deepstack = thinker.vision_tower(pixels.astype(dtype), grid)
            embeds = embeds.astype(inputs_embeds.dtype)
            token_mask = input_ids == token_id
            # Upstream requires the counts to be equal, for images and videos alike.
            _raise_on_feature_count_mismatch(token_mask, embeds, inputs_embeds)
            inputs_embeds = _masked_scatter_no_numpy(
                inputs_embeds,
                mx.broadcast_to(mx.expand_dims(token_mask, -1), inputs_embeds.shape),
                embeds,
            )
            if deepstack is not None:
                visual_masks.append(token_mask)
                visual_levels.append(deepstack)

        features = thinker_module.InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds,
            visual_pos_masks=tuple(visual_masks) if visual_masks else None,
            deepstack_visual_embeds=(
                [tuple(rows) for rows in zip(*visual_levels)] if visual_levels else None
            ),
        )
        return _attach_position_ids(features, kwargs["position_ids"])

    original_language_call = language_module.LanguageModel.__call__

    @wraps(original_language_call)
    def training_language_call(
        self, inputs, inputs_embeds=None, mask=None, cache=None,
        visual_pos_masks=None, deepstack_visual_embeds=None, **kwargs,
    ):
        # Upstream's body for explicit positions, minus its traced-illegal `mx.eval`.
        position_ids = kwargs.get("position_ids")
        replaced = isinstance(deepstack_visual_embeds, list)
        if not (getattr(self, "training", False) or replaced) or position_ids is None or cache is not None:
            return original_language_call(
                self, inputs, inputs_embeds, mask, cache,
                visual_pos_masks, deepstack_visual_embeds, **kwargs,
            )
        captures = kwargs.get("output_hidden_states", False) or kwargs.get("output_hidden_state_idx") is not None
        out = self.model(
            inputs,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            output_hidden_states=kwargs.get("output_hidden_states", False),
            output_hidden_state_idx=kwargs.get("output_hidden_state_idx"),
        )
        out, hidden_states = out if captures else (out, None)
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(out)
        else:
            logits = self.lm_head(out)
        return language_module.LanguageModelOutput(logits=logits, hidden_states=hidden_states)

    original_model_call = module.Model.__call__

    @wraps(original_model_call)
    def training_model_call(
        self, input_ids, pixel_values=None, pixel_values_videos=None, mask=None, cache=None, **kwargs
    ):
        # Upstream's thinker call would bypass the patched embedder.
        if not getattr(self, "training", False) or kwargs.get("position_ids") is None:
            return original_model_call(
                self, input_ids, pixel_values, pixel_values_videos, mask, cache, **kwargs
            )
        audio = {
            key: kwargs.pop(key)
            for key in ("input_features", "feature_attention_mask", "input_features_mask", "audio_feature_lengths")
            if key in kwargs
        }
        features = self.get_input_embeddings(
            input_ids, pixel_values, pixel_values_videos=pixel_values_videos, mask=mask, **audio, **kwargs
        )
        return self.thinker.language_model(
            input_ids, mask=mask, cache=cache,
            **{"pixel_values": pixel_values, "pixel_values_videos": pixel_values_videos,
               **features.to_dict(), **kwargs},
        )

    thinker_module.masked_scatter = _masked_scatter_no_numpy
    _patch_method(vision_module.Attention, "__call__", attention)
    _patch_method(vision_module.Qwen3VLMoEVisionBlock, "__call__", block)
    _patch_method(vision_module.VisionModel, "rot_pos_emb", rot_pos_emb)
    _patch_method(vision_module.VisionModel, "fast_pos_embed_interpolate", pos_embed_interpolate)
    _patch_method(vision_module.VisionModel, "__call__", vision_call)
    _patch_method(backbone_cls, "_deepstack_process", patched_deepstack)
    _patch_method(backbone_cls, "__call__", training_backbone_call)
    original_get_input_embeddings = module.Model.get_input_embeddings
    _patch_explicit_position_embeddings(module.Model, patched_get_input_embeddings)
    _patch_method(language_module.LanguageModel, "__call__", training_language_call)
    _patch_method(module.Model, "__call__", training_model_call)
    _PATCHED_ARCHES.add("qwen3_omni_moe")
    _MIXED_MEDIA_EMBEDDERS.add(module.Model.get_input_embeddings)


def _install_glm_ocr_compile_patches():
    """Install compile-safe GLM OCR vision and embedding patches."""

    try:
        module = importlib.import_module("mlx_vlm.models.glm_ocr.glm_ocr")
        vision_module = importlib.import_module("mlx_vlm.models.glm_ocr.vision")
    except Exception:
        return

    InputEmbeddingsFeatures = module.InputEmbeddingsFeatures

    def patched_glm_attention(self, hidden_states, cu_seqlens, position_embeddings):
        import mlx.core as mx

        seq_length = hidden_states.shape[0]
        qkv = self.qkv(hidden_states)
        qkv = qkv.reshape(seq_length, 3, self.num_heads, -1).transpose(1, 0, 2, 3)
        q, k, v = mx.split(qkv, 3, axis=0)
        q = self.q_norm(q.squeeze(0))
        k = self.k_norm(k.squeeze(0))
        v = v.squeeze(0)

        cos, sin = position_embeddings
        q, k = vision_module.apply_rotary_pos_emb_vision(q, k, cos, sin)

        q = q.transpose(1, 0, 2)[None, ...]
        k = k.transpose(1, 0, 2)[None, ...]
        v = v.transpose(1, 0, 2)[None, ...]

        split_indices = _split_points(cu_seqlens)
        q_splits = mx.split(q, split_indices, axis=2)
        k_splits = mx.split(k, split_indices, axis=2)
        v_splits = mx.split(v, split_indices, axis=2)

        outputs = []
        for q_chunk, k_chunk, v_chunk in zip(q_splits, k_splits, v_splits):
            outputs.append(
                mx.fast.scaled_dot_product_attention(
                    q_chunk, k_chunk, v_chunk, scale=self.scale, mask=None
                )
            )

        attn_output = mx.concatenate(outputs, axis=2)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(seq_length, -1)
        return self.proj(attn_output)

    def patched_glm_rot_pos_emb(self, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        pos_ids = []
        for t, h, w in grid_spec:
            hpos_ids = mx.expand_dims(mx.arange(int(h)), 1)
            hpos_ids = mx.repeat(hpos_ids, int(w), axis=1)
            hpos_ids = hpos_ids.reshape(
                int(h) // self.spatial_merge_size,
                self.spatial_merge_size,
                int(w) // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            hpos_ids = mx.transpose(hpos_ids, (0, 2, 1, 3)).flatten()

            wpos_ids = mx.expand_dims(mx.arange(int(w)), 0)
            wpos_ids = mx.repeat(wpos_ids, int(h), axis=0)
            wpos_ids = wpos_ids.reshape(
                int(h) // self.spatial_merge_size,
                self.spatial_merge_size,
                int(w) // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            wpos_ids = mx.transpose(wpos_ids, (0, 2, 1, 3)).flatten()

            stacked_pos_ids = mx.stack([hpos_ids, wpos_ids], axis=-1)
            pos_ids.append(mx.tile(stacked_pos_ids, (int(t), 1)))

        pos_ids = mx.concatenate(pos_ids, axis=0)
        max_grid_size = max(max(int(h), int(w)) for _, h, w in grid_spec)
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb = rotary_pos_emb_full[pos_ids].reshape(pos_ids.shape[0], -1)
        emb = mx.concatenate((rotary_pos_emb, rotary_pos_emb), axis=-1)
        return (mx.cos(emb), mx.sin(emb)), pos_ids

    def patched_glm_vision_call(self, hidden_states, grid_thw, output_hidden_states=None):

        grid_spec = _grid_to_tuple(grid_thw)
        hidden_states = self.patch_embed(hidden_states)
        position_embeddings, _ = self.rot_pos_emb(grid_spec)
        cu_seqlens = _build_cu_seqlens(grid_spec)

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )

        hidden_states = self.post_layernorm(hidden_states)
        hidden_states = hidden_states.reshape(
            -1,
            self.spatial_merge_size,
            self.spatial_merge_size,
            hidden_states.shape[-1],
        )
        hidden_states = self.downsample(hidden_states).reshape(
            -1, self.config.out_hidden_size
        )
        return self.merger(hidden_states)

    def patched_glm_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        if pixel_values is None:
            pixel_values = kwargs.get("pixel_values_videos", None)
        image_grid_thw = kwargs.get("image_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        mask = kwargs.get("mask", None)
        explicit_position_ids = kwargs.get("position_ids", None)
        grid_thw = image_grid_thw if image_grid_thw is not None else video_grid_thw

        if pixel_values is None:
            self.language_model._position_ids = None
            self.language_model._rope_deltas = None
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        pixel_values = pixel_values.astype(dtype)
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        cached = kwargs.get("cached_image_features", None)
        hidden_states = (
            cached
            if cached is not None
            else self.vision_tower(pixel_values, grid_thw, output_hidden_states=False)
        )

        final_inputs_embeds = self.merge_input_ids_with_image_features(
            self.config.image_token_id,
            self.config.video_token_id,
            hidden_states,
            inputs_embeds,
            input_ids,
        )

        position_ids = explicit_position_ids
        if position_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
            position_ids, rope_deltas = self.language_model.get_rope_index(
                input_ids, image_grid_thw, video_grid_thw, mask
            )
            self.language_model._position_ids = position_ids
            self.language_model._rope_deltas = rope_deltas

        features = InputEmbeddingsFeatures(inputs_embeds=final_inputs_embeds)
        return _attach_position_ids(features, position_ids)

    _patch_method(vision_module.GlmOcrVisionAttention, "__call__", patched_glm_attention)
    _patch_method(vision_module.VisionModel, "rot_pos_emb", patched_glm_rot_pos_emb)
    _patch_method(vision_module.VisionModel, "__call__", patched_glm_vision_call)
    _patch_explicit_position_embeddings(module.Model, patched_glm_get_input_embeddings)
    _PATCHED_ARCHES.add("glm_ocr")


def _install_dots_ocr_compile_patches():
    """Install compile-safe dots_ocr vision and merge patches: the tower reads the grid on the host and reduces the same
    array with mx.max; the merge counts placeholders on the device."""

    module = _try_import_module("mlx_vlm.models.dots_ocr.dots_ocr")
    vision_module = _try_import_module("mlx_vlm.models.dots_ocr.vision")
    if module is None or vision_module is None:
        return

    apply_rotary_pos_emb_vision = vision_module.apply_rotary_pos_emb_vision

    def patched_get_pos_ids_by_grid(self, grid_thw):
        import mlx.core as mx

        merge = self.spatial_merge_size
        pos_ids = []
        for t, h, w in _grid_to_tuple(grid_thw):
            hpos_ids = mx.repeat(mx.arange(h).reshape(h, 1), w, axis=1)
            hpos_ids = hpos_ids.reshape(h // merge, merge, w // merge, merge)
            hpos_ids = hpos_ids.transpose(0, 2, 1, 3).flatten()

            wpos_ids = mx.repeat(mx.arange(w).reshape(1, w), h, axis=0)
            wpos_ids = wpos_ids.reshape(h // merge, merge, w // merge, merge)
            wpos_ids = wpos_ids.transpose(0, 2, 1, 3).flatten()

            pos_ids.append(mx.tile(mx.stack([hpos_ids, wpos_ids], axis=-1), (t, 1)))
        return pos_ids

    def patched_rot_pos_emb(self, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        pos_ids = mx.concatenate(self.get_pos_ids_by_grid(grid_spec), axis=0)
        max_grid_size = max(max(h, w) for _, h, w in grid_spec)
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        return rotary_pos_emb_full[pos_ids].reshape(pos_ids.shape[0], -1)

    def patched_vision_call(self, hidden_states, grid_thw, output_hidden_states=None):
        del output_hidden_states

        grid_spec = _grid_to_tuple(grid_thw)
        hidden_states = self.patch_embed(hidden_states, grid_spec)
        rotary_pos_emb = self.rot_pos_emb(grid_spec)
        cu_seqlens = _build_cu_seqlens(grid_spec)

        for block in self.blocks:
            hidden_states = block(
                hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb
            )

        if self.config.post_norm:
            hidden_states = self.post_trunk_norm(hidden_states)
        return self.merger(hidden_states)

    def patched_attention(self, hidden_states, cu_seqlens, rotary_pos_emb):
        import mlx.core as mx

        seq_length = hidden_states.shape[0]
        qkv = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1)
        qkv = qkv.transpose(1, 0, 2, 3)
        q, k, v = mx.split(qkv, 3)

        q = apply_rotary_pos_emb_vision(mx.expand_dims(q, 0), rotary_pos_emb)[0]
        k = apply_rotary_pos_emb_vision(mx.expand_dims(k, 0), rotary_pos_emb)[0]
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        split_indices = _split_points(cu_seqlens)
        attn_outputs = [
            mx.fast.scaled_dot_product_attention(
                q_chunk, k_chunk, v_chunk, scale=self.scale
            )
            for q_chunk, k_chunk, v_chunk in zip(
                mx.split(q, split_indices, axis=2),
                mx.split(k, split_indices, axis=2),
                mx.split(v, split_indices, axis=2),
            )
        ]
        output = mx.concatenate(attn_outputs, axis=2)
        output = output.transpose(0, 2, 1, 3).reshape(seq_length, -1)
        return self.proj(output)

    _patch_method(
        vision_module.VisionModel, "get_pos_ids_by_grid", patched_get_pos_ids_by_grid
    )
    _patch_method(vision_module.VisionModel, "rot_pos_emb", patched_rot_pos_emb)
    _patch_method(vision_module.VisionModel, "__call__", patched_vision_call)
    _patch_method(vision_module.VisionAttention, "__call__", patched_attention)
    _patch_staticmethod(
        module.Model,
        "merge_input_ids_with_image_features",
        _merge_exclusive_special_token_features,
    )
    _PATCHED_ARCHES.add("dots_ocr")


def _install_kimi_k3_compile_patches():
    """Only kimi_k3's merge reads back on the host (numpy); its tower takes a Python grid."""

    module = _try_import_module("mlx_vlm.models.kimi_k3.kimi_k3")
    if module is None:
        return

    def patched_prepare_inputs_for_multimodal(
        self, image_features, inputs_embeds, input_ids, image_token_id=None
    ):
        import mlx.core as mx

        candidates = []
        for token_id in (
            image_token_id,
            self.config.image_token_index,
            getattr(self.config, "media_placeholder_token_id", None),
        ):
            if token_id is None:
                continue
            if isinstance(token_id, mx.array):
                if token_id.size == 0:
                    continue
                token_id = token_id.item()
            token_id = int(token_id)
            if token_id not in candidates:
                candidates.append(token_id)

        image_mask = mx.zeros(input_ids.shape, dtype=mx.bool_)
        for token_id in candidates:
            image_mask = mx.logical_or(image_mask, input_ids == token_id)

        _raise_on_feature_count_mismatch(image_mask, image_features, inputs_embeds)
        merged, _ = _merge_sequence_mask_features(
            image_mask, image_features.astype(inputs_embeds.dtype), inputs_embeds
        )
        return merged

    _patch_method(
        module.Model,
        "_prepare_inputs_for_multimodal",
        patched_prepare_inputs_for_multimodal,
    )
    _PATCHED_ARCHES.add("kimi_k3")


_MUSE_GLIMMER_VISION_MAX_PATCHES = 16384


def _muse_glimmer_encode_chunked(tower, pixel_values, grid, pool):
    """mlx-vlm >= 0.8.6's VisionModel.__call__ on a host grid: a long clip encodes a few temporal groups at a time."""

    import mlx.core as mx

    if pixel_values.shape[0] <= _MUSE_GLIMMER_VISION_MAX_PATCHES:
        return tower._encode(pixel_values, grid, pool)
    outputs, offset = [], 0
    for temporal, height, width in grid:
        step = max(1, _MUSE_GLIMMER_VISION_MAX_PATCHES // (height * width))
        for start in range(0, temporal, step):
            groups = min(step, temporal - start)
            end = offset + groups * height * width
            features = tower._encode(pixel_values[offset:end], [(groups, height, width)], pool)
            try:  # bounds eager peak memory; mx.compile and mx.vmap refuse eval inside a trace
                mx.eval(features)
            except ValueError:
                pass
            outputs.append(features)
            offset = end
    return mx.concatenate(outputs)


def _merged_muse_glimmer_modalities(model, input_ids, inputs_embeds, pixel_values, kwargs):
    """mlx-vlm >= 0.8.6's Muse Glimmer merge, which encodes and inserts images and videos apart; its placeholder counts
    go unchecked under a trace."""

    config = model.config
    video_values = kwargs.get("pixel_values_videos")
    image_grid, video_grid = kwargs.get("image_grid_thw"), kwargs.get("video_grid_thw")
    if video_values is None and video_grid is not None and image_grid is None:
        video_values, pixel_values = pixel_values, None

    def insert(embeds, mask, rows):
        rows = rows.astype(embeds.dtype)
        _raise_on_feature_count_mismatch(mask, rows, embeds)
        return _merge_sequence_mask_features(mask, rows, embeds)[0]

    features = kwargs.get("cached_image_features")
    if features is not None and video_values is None:
        # A cached stream can hold both modalities in token order.
        mask = (input_ids == config.image_token_id) | (input_ids == config.video_token_id)
        return insert(inputs_embeds, mask, features)
    if features is None and pixel_values is not None:
        features = model._encode_vision(pixel_values, image_grid)
    if features is not None:
        inputs_embeds = insert(inputs_embeds, input_ids == config.image_token_id, features)
    if video_values is not None:
        video = model._encode_vision(video_values, video_grid, is_video=True)
        inputs_embeds = insert(inputs_embeds, input_ids == config.video_token_id, video)
    return inputs_embeds


def _install_muse_glimmer_compile_patches():
    """Install compile-safe muse_glimmer patches: the tower reads the grid on the host, and the merge skips its placeholder count check under a trace."""

    module = _try_import_module("mlx_vlm.models.muse_glimmer.muse_glimmer")
    vision_module = _try_import_module("mlx_vlm.models.muse_glimmer.vision")
    if module is None or vision_module is None:
        return

    InputEmbeddingsFeatures = module.InputEmbeddingsFeatures

    def patched_vision_call(self, pixel_values, grid_thw, *, is_video=False):
        import mlx.core as mx

        grid = [list(row) for row in _grid_to_tuple(grid_thw)]
        if hasattr(self, "_encode"):
            return _muse_glimmer_encode_chunked(self, pixel_values, grid, self.video_pool_factor if is_video else 1)
        full_split_points = vision_module._cu_seqlens(grid)[1:-1]
        window_index, window_cu = vision_module._window_index(
            grid, self.config.pos_emb_height
        )
        window_split_points = window_cu[1:-1]

        hidden_states = self.ln_pre(self.patch_embedder(pixel_values, grid))
        positions = vision_module._position_ids(grid)
        if window_index is not None:
            hidden_states = hidden_states[window_index]
            positions = positions[window_index]
        cos, sin = self._rotary(positions)

        for idx, block in enumerate(self.layers):
            split_points = (
                full_split_points
                if self.config.layer_types[idx] == "full_attention"
                else window_split_points
            )
            hidden_states = block(hidden_states, split_points, cos, sin)

        if window_index is not None:
            hidden_states = hidden_states[mx.argsort(window_index)]
        return self._pixel_shuffle(self.ln_post(hidden_states), grid)

    def patched_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        language_model = self.language_model.model
        inputs_embeds = language_model.embed_norm(language_model.embed_tokens(input_ids))
        if hasattr(self, "_encode_vision"):
            return InputEmbeddingsFeatures(inputs_embeds=_merged_muse_glimmer_modalities(
                self, input_ids, inputs_embeds, pixel_values, kwargs))
        if pixel_values is None:
            pixel_values = kwargs.get("pixel_values_videos")
        if pixel_values is None:
            return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

        grid_thw = kwargs.get("image_grid_thw")
        if grid_thw is None:
            grid_thw = kwargs.get("video_grid_thw")
        cached = kwargs.get("cached_image_features")
        image_features = (
            cached
            if cached is not None
            else self._encode_image(pixel_values, image_grid_thw=grid_thw)
        ).astype(inputs_embeds.dtype)

        token_mask = (input_ids == self.config.image_token_id) | (
            input_ids == self.config.video_token_id
        )
        _raise_on_feature_count_mismatch(token_mask, image_features, inputs_embeds)
        merged, _ = _merge_sequence_mask_features(
            token_mask, image_features, inputs_embeds
        )
        return InputEmbeddingsFeatures(inputs_embeds=merged)

    _patch_method(vision_module.VisionModel, "__call__", patched_vision_call)
    _patch_method(module.Model, "get_input_embeddings", patched_get_input_embeddings)
    _PATCHED_ARCHES.add("muse_glimmer")


def _install_minimax_m3_vl_compile_patches():
    """Install compile-safe minimax_m3_vl patches: host reads of the grid go through `_segment_grid_thw`, the encoder
    splits on cumulative lengths read back, and the merge compares counts on the host."""

    module = _try_import_module("mlx_vlm.models.minimax_m3_vl.minimax_m3_vl")
    vision_module = _try_import_module("mlx_vlm.models.minimax_m3_vl.vision")
    if module is None or vision_module is None:
        return

    def patched_segment_grid_thw(self, grid_thw):
        max_frames = self.config.vision_segment_max_frames
        segments = []
        for t, h, w in _grid_to_tuple(grid_thw):
            if max_frames is None or t <= max_frames:
                segments.append((t, h, w))
                continue
            for start in range(0, t, max_frames):
                segments.append((min(max_frames, t - start), h, w))
        return segments

    def patched_transformer_call(
        self, pixel_values, grid_thw, output_hidden_states=False
    ):
        import mlx.core as mx

        hidden_states = self.embeddings(pixel_values).reshape(
            -1, self.config.hidden_size
        )
        hidden_states = self.pre_layrnorm(hidden_states)
        rotary_pos_emb = self._rotary_pos_emb(grid_thw)
        rotary_pos_emb = (mx.cos(rotary_pos_emb), mx.sin(rotary_pos_emb))

        seqlens = [t * h * w for t, h, w in self._segment_grid_thw(grid_thw)]
        # A tuple instead of the upstream array: the attention below splits on
        # these boundaries, which has to stay a host value under the tracer.
        return self.encoder(
            hidden_states,
            tuple(accumulate(seqlens, initial=0)),
            rotary_pos_emb,
            output_hidden_states=output_hidden_states,
        )

    def patched_attention(self, hidden_states, cu_seqlens, rotary_pos_emb=None):
        import mlx.core as mx

        seq_length = hidden_states.shape[0]
        q = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        k = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        v = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1)

        if rotary_pos_emb is not None:
            q = vision_module._apply_vision_rope(
                mx.expand_dims(q, axis=0), rotary_pos_emb
            )[0]
            k = vision_module._apply_vision_rope(
                mx.expand_dims(k, axis=0), rotary_pos_emb
            )[0]

        q = q.transpose(1, 0, 2)[None]
        k = k.transpose(1, 0, 2)[None]
        v = v.transpose(1, 0, 2)[None]

        split_points = _split_points(cu_seqlens)
        if not split_points:
            output = vision_module.ensure_fused_sdpa(q, k, v, self.scale)
        else:
            splits = [
                mx.split(tensor, split_points, axis=2) for tensor in (q, k, v)
            ]
            outputs = [
                vision_module.ensure_fused_sdpa(q_i, k_i, v_i, self.scale)
                for q_i, k_i, v_i in zip(*splits)
            ]
            output = mx.concatenate(outputs, axis=2)
        output = output[0].transpose(1, 0, 2).reshape(seq_length, -1)
        return self.out_proj(output)

    def patched_merge_visual_tokens(self, visual_features, grid_thw):
        import mlx.core as mx

        merge_size = self.config.vision_config.spatial_merge_size
        feature_dim = visual_features.shape[-1]
        outputs = []
        offset = 0
        for t, h, w in _grid_to_tuple(grid_thw):
            length = t * h * w
            features = visual_features[offset : offset + length]
            offset += length
            features = features.reshape(
                t,
                h // merge_size,
                w // merge_size,
                merge_size,
                merge_size,
                feature_dim,
            )
            features = features.reshape(-1, merge_size * merge_size * feature_dim)
            outputs.append(self.patch_merge_mlp(features))
        return mx.concatenate(outputs, axis=0)

    def patched_merge_input_ids_with_visual_features(
        inputs_embeds,
        input_ids,
        image_features=None,
        video_features=None,
        image_token_index=None,
        video_token_index=None,
    ):
        import mlx.core as mx

        visual_mask = mx.zeros(input_ids.shape, dtype=mx.bool_)
        for features, token_index in (
            (image_features, image_token_index),
            (video_features, video_token_index),
        ):
            if features is None:
                continue
            special_mask = input_ids == token_index
            _raise_on_feature_count_mismatch(special_mask, features, inputs_embeds)
            inputs_embeds, _ = _merge_sequence_mask_features(
                special_mask, features, inputs_embeds
            )
            visual_mask = visual_mask | special_mask
        return inputs_embeds, visual_mask

    _patch_method(
        vision_module.MiniMaxVisionTransformer,
        "_segment_grid_thw",
        patched_segment_grid_thw,
    )
    _patch_method(
        vision_module.MiniMaxVisionTransformer, "__call__", patched_transformer_call
    )
    _patch_method(vision_module.MiniMaxVisionAttention, "__call__", patched_attention)
    _patch_method(module.Model, "_merge_visual_tokens", patched_merge_visual_tokens)
    _patch_staticmethod(
        module.Model,
        "merge_input_ids_with_visual_features",
        patched_merge_input_ids_with_visual_features,
    )
    _PATCHED_ARCHES.add("minimax_m3_vl")


def _install_ernie4_5_moe_vl_compile_patches():
    """Install compile-safe ernie4_5_moe_vl vision, resampler and merge patches; they take the grid as Python tuples
    because each part otherwise reads it back on the host."""

    module = _try_import_module("mlx_vlm.models.ernie4_5_moe_vl.ernie4_5_moe_vl")
    vision_module = _try_import_module("mlx_vlm.models.ernie4_5_moe_vl.vision")
    if module is None or vision_module is None:
        return

    import numpy as np

    def patched_rot_pos_emb(self, grid_thw, num_pad=0):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        merge = self.spatial_merge_size
        pos_ids = []
        for t, h, w in grid_spec:
            hpos_ids = np.tile(np.arange(h).reshape(-1, 1), (1, w))
            wpos_ids = np.tile(np.arange(w).reshape(1, -1), (h, 1))
            hpos_ids = hpos_ids.reshape(h // merge, merge, w // merge, merge)
            wpos_ids = wpos_ids.reshape(h // merge, merge, w // merge, merge)
            hpos_ids = np.transpose(hpos_ids, (0, 2, 1, 3)).flatten()
            wpos_ids = np.transpose(wpos_ids, (0, 2, 1, 3)).flatten()
            pos_ids.append(np.tile(np.stack([hpos_ids, wpos_ids], axis=-1), (t, 1)))
        pos_ids = np.concatenate(pos_ids, axis=0)
        if num_pad > 0:
            pos_ids = np.concatenate(
                [pos_ids, np.zeros((num_pad, 2), dtype=pos_ids.dtype)], axis=0
            )
        max_grid_size = max(max(h, w) for _, h, w in grid_spec)
        rotary = self.rotary_pos_emb(max_grid_size)
        return rotary[mx.array(pos_ids, dtype=mx.int32)].reshape(pos_ids.shape[0], -1)

    def patched_vision_call(
        self, hidden_states, grid_thw, output_hidden_states=None, num_pad=0
    ):
        del output_hidden_states
        grid_spec = _grid_to_tuple(grid_thw)
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_spec, num_pad=num_pad)
        # One segment per image, not per frame, as upstream builds it.
        cu_seqlens = [0]
        for t, h, w in grid_spec:
            cu_seqlens.append(cu_seqlens[-1] + t * h * w)
        if num_pad > 0:
            cu_seqlens.append(cu_seqlens[-1] + num_pad)
        for block in self.blocks:
            hidden_states = block(
                hidden_states, cu_seqlens=tuple(cu_seqlens), rotary_pos_emb=rotary_pos_emb
            )
        return self.ln(hidden_states)

    def patched_attention(self, x, cu_seqlens, rotary_pos_emb=None):
        import mlx.core as mx

        seq_length = x.shape[0]
        qkv = (
            self.qkv(x).reshape(seq_length, 3, self.num_heads, -1).transpose(1, 0, 2, 3)
        )
        q, k, v = mx.split(qkv, 3)
        q = vision_module.apply_rotary_pos_emb_vision(mx.expand_dims(q, 0), rotary_pos_emb)[0]
        k = vision_module.apply_rotary_pos_emb_vision(mx.expand_dims(k, 0), rotary_pos_emb)[0]
        q, k, v = (tensor.transpose(0, 2, 1, 3) for tensor in (q, k, v))

        # Upstream splits at its first two boundaries only, which leaves empty
        # segments for one or two images; an empty segment crashes the compiled
        # attention kernel, so those are dropped and the rest kept as upstream has them.
        lengths = [end - start for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:])]
        split_points = sorted(
            {point for point in (lengths[0], sum(lengths[:2])) if 0 < point < seq_length}
        )
        segments = zip(*(mx.split(tensor, split_points, axis=2) for tensor in (q, k, v)))
        output = mx.concatenate(
            [
                mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
                for q, k, v in segments
            ],
            axis=2,
        )
        return self.proj(output.transpose(0, 2, 1, 3).reshape(seq_length, -1))

    def patched_resampler_call(self, x, grid_thw):
        import mlx.core as mx

        x = self.spatial_linear(self.spatial_conv_reshape(x))
        if self.use_temporal_conv:
            grid = np.array(_grid_to_tuple(grid_thw), dtype=np.int64)
            spatial_sizes = grid[:, 1:].prod(-1) // (self.spatial_conv_size**2)
            tokens = grid.prod(-1) // (self.spatial_conv_size**2)
            offsets = np.concatenate([[0], tokens.cumsum()[:-1]])
            assert (
                self.temporal_conv_size == 2
            ), f"Hard Code: temporal_conv_size==2, got: {self.temporal_conv_size}"

            def frame_rows(first):
                rows = []
                for temporal_size, spatial_size, offset in zip(grid[:, 0], spatial_sizes, offsets):
                    start = first if temporal_size > 1 else 0
                    for frame in range(start, temporal_size, 2):
                        rows.append(
                            np.arange(offset + frame * spatial_size, offset + (frame + 1) * spatial_size)
                        )
                return mx.array(np.concatenate(rows).astype(np.int32))

            x = mx.concatenate([x[frame_rows(0), :], x[frame_rows(1), :]], axis=-1)
            x = self.temporal_linear(x)
        return self.after_norm(self.mlp(x))

    def patched_merge(self, image_features, inputs_embeds, input_ids):
        return _merge_exclusive_special_token_features(
            self.config.image_token_id,
            self.config.video_token_id,
            image_features,
            inputs_embeds,
            input_ids,
        )

    _patch_method(vision_module.VisionModel, "rot_pos_emb", patched_rot_pos_emb)
    _patch_method(vision_module.VisionModel, "__call__", patched_vision_call)
    _patch_method(vision_module.VisionAttention, "__call__", patched_attention)
    _patch_method(module.VariableResolutionResamplerModel, "__call__", patched_resampler_call)
    _patch_method(module.Model, "_merge_input_ids_with_image_features", patched_merge)
    _PATCHED_ARCHES.add("ernie4_5_moe_vl")


# glm4v_moe's attention already builds its block mask from host values.
_GLM4V_COMPILE_FAMILIES = {
    "glm4v": ("Glm4vVisionRotaryEmbedding", "Glm4vVisionAttention"),
    "glm4v_moe": ("Glm4vMoeVisionRotaryEmbedding", None),
}


def _install_glm4v_family_compile_patches(arch):
    """Compile-safe glm4v / glm4v_moe tower, merge and embedder (grid as host tuples)."""

    module = _try_import_module(f"mlx_vlm.models.{arch}.{arch}")
    vision_module = _try_import_module(f"mlx_vlm.models.{arch}.vision")
    if module is None or vision_module is None:
        return
    rotary_name, attention_name = _GLM4V_COMPILE_FAMILIES[arch]
    InputEmbeddingsFeatures = module.InputEmbeddingsFeatures
    apply_rotary_pos_emb_vision = vision_module.apply_rotary_pos_emb_vision

    def patched_vision_rotary(self, seqlen):
        import mlx.core as mx

        inv_freq = 1.0 / (
            self.theta ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        return mx.outer(mx.arange(int(seqlen), dtype=inv_freq.dtype), inv_freq)

    def patched_rot_pos_emb(self, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        merge = self.spatial_merge_size
        pos_ids = []
        for t, h, w in grid_spec:
            hpos_ids = mx.repeat(mx.arange(h).reshape(h, 1), w, axis=1)
            hpos_ids = hpos_ids.reshape(h // merge, merge, w // merge, merge)
            hpos_ids = hpos_ids.transpose(0, 2, 1, 3).flatten()

            wpos_ids = mx.repeat(mx.arange(w).reshape(1, w), h, axis=0)
            wpos_ids = wpos_ids.reshape(h // merge, merge, w // merge, merge)
            wpos_ids = wpos_ids.transpose(0, 2, 1, 3).flatten()

            pos_ids.append(mx.tile(mx.stack([hpos_ids, wpos_ids], axis=-1), (t, 1)))

        pos_ids = mx.concatenate(pos_ids, axis=0)
        max_grid_size = max(max(h, w) for _, h, w in grid_spec)
        rotary_pos_emb = self.rotary_pos_emb(max_grid_size)[pos_ids]
        return rotary_pos_emb.reshape(pos_ids.shape[0], -1), pos_ids

    def patched_vision_call(self, hidden_states, grid_thw, output_hidden_states=None):
        del output_hidden_states

        grid_spec = _grid_to_tuple(grid_thw)
        hidden_states = self.patch_embed(hidden_states)
        hidden_states = self.post_conv_layernorm(hidden_states)
        rotary_pos_emb, image_type_ids = self.rot_pos_emb(grid_spec)

        cu_seqlens = _build_cu_seqlens(grid_spec)
        # A tuple keeps the lengths on the host inside the embeddings.
        seqlens = tuple(end - start for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]))
        hidden_states = self.embeddings(
            hidden_states, seqlens, grid_spec, image_type_ids[:, 0], image_type_ids[:, 1]
        )

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb
            )

        hidden_states = self.post_layernorm(hidden_states)
        hidden_states = hidden_states.reshape(
            -1, self.spatial_merge_size, self.spatial_merge_size, hidden_states.shape[-1]
        )
        hidden_states = self.downsample(hidden_states).reshape(
            -1, self.config.out_hidden_size
        )
        return self.merger(hidden_states)

    def patched_attention(self, x, cu_seqlens, rotary_pos_emb=None):
        import mlx.core as mx

        seq_length = x.shape[0]
        qkv = self.qkv(x).reshape(seq_length, 3, self.num_heads, -1).transpose(1, 0, 2, 3)
        q, k, v = mx.split(qkv, 3)
        q = apply_rotary_pos_emb_vision(mx.expand_dims(q, 0), rotary_pos_emb)[0]
        k = apply_rotary_pos_emb_vision(mx.expand_dims(k, 0), rotary_pos_emb)[0]
        q, k, v = (tensor.transpose(0, 2, 1, 3) for tensor in (q, k, v))

        # Upstream's first-two-boundary split, minus the empty segments that crash compiled SDPA.
        lengths = [end - start for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:])]
        split_points = sorted(
            {point for point in (lengths[0], sum(lengths[:2])) if 0 < point < seq_length}
        )
        segments = zip(*(mx.split(tensor, split_points, axis=2) for tensor in (q, k, v)))
        output = mx.concatenate(
            [
                mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
                for q, k, v in segments
            ],
            axis=2,
        )
        return self.proj(output.transpose(0, 2, 1, 3).reshape(seq_length, -1))

    def patched_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        image_grid_thw = kwargs.get("image_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        grid_thw = image_grid_thw if image_grid_thw is not None else video_grid_thw

        if pixel_values is None:
            self.language_model._position_ids = None
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        cached = kwargs.get("cached_image_features", None)
        # Upstream's split + concatenate of the tower output is the identity.
        hidden_states = (
            cached
            if cached is not None
            else self.vision_tower(pixel_values.astype(dtype), grid_thw, output_hidden_states=False)
        )
        final_inputs_embeds = self.merge_input_ids_with_image_features(
            self.config.image_token_id,
            self.config.video_token_id,
            hidden_states,
            inputs_embeds,
            input_ids,
        )
        features = InputEmbeddingsFeatures(inputs_embeds=final_inputs_embeds)
        return _attach_position_ids(features, kwargs["position_ids"])

    _patch_method(getattr(vision_module, rotary_name), "__call__", patched_vision_rotary)
    _patch_method(vision_module.VisionModel, "rot_pos_emb", patched_rot_pos_emb)
    _patch_method(vision_module.VisionModel, "__call__", patched_vision_call)
    if attention_name is not None:
        _patch_method(getattr(vision_module, attention_name), "__call__", patched_attention)
    _patch_staticmethod(
        module.Model,
        "merge_input_ids_with_image_features",
        _merge_exclusive_special_token_features,
    )
    _patch_explicit_position_embeddings(module.Model, patched_get_input_embeddings)
    _PATCHED_ARCHES.add(arch)


def prepare_sharded_ngram_tables(model) -> None:
    try:
        modules = list(model.modules())
    except Exception:
        return
    for module in modules:
        table = getattr(module, "ngram_embedding", None)
        if type(table).__name__ != "ShardedEmbedding" or not hasattr(module, "ngram_heads_offsets"):
            continue
        offsets, sizes = module.ngram_heads_offsets.tolist(), module.ngram_heads_vocab_sizes.tolist()
        vars(table)["_unsloth_column_ranges"] = tuple((o, o + n) for o, n in zip(offsets, sizes))


def _device_sharded_gather(table, indices):
    import mlx.core as mx

    columns = indices.shape[-1]
    flat = indices.reshape(-1, columns)
    offsets = table.shard_offsets
    ranges = vars(table).get("_unsloth_column_ranges")
    if ranges is None or len(ranges) != columns:
        ranges = ((0, offsets[-1]),) * columns
    parts = []
    for column, (low, high) in enumerate(ranges):
        ids, total = flat[:, column], None
        for shard in range(bisect_right(offsets, low) - 1, bisect_right(offsets, high - 1)):
            local = ids - offsets[shard]
            hit = (local >= 0) & (local < table.shard_sizes[shard])
            rows = table.shards[shard](mx.where(hit, local, 0).astype(mx.int32))
            rows = mx.where(hit[:, None], rows, mx.zeros_like(rows))
            total = rows if total is None else total + rows
        parts.append(mx.zeros_like(total) + total)
    return mx.stack(parts, axis=1).reshape(*indices.shape, table.dims)


_QWEN4_NGRAM_ARCHES = ("qwen4_exp", "qwen4_moe_text")


def _install_qwen4_exp_compile_patches():
    """qwen4_exp's n-gram table picks shards from ids read on the host; every training step gathers on device instead."""
    language = _try_import_module("mlx_vlm.models.qwen4_exp.language")
    sharded = getattr(language, "ShardedEmbedding", None)
    if not isinstance(sharded, type):
        _VERIFIED_TRAINING_ARCHES.difference_update(_QWEN4_NGRAM_ARCHES)
        _PATCHED_ARCHES.difference_update(_QWEN4_NGRAM_ARCHES)
        return
    native = getattr(sharded.__call__, "_unsloth_native", sharded.__call__)

    from .utils import mlx_training_patches_active

    def patched_call(self, indices, *args, **kwargs):
        # Unsloth Studio may serve oMLX's qwen4_exp here, whose table takes column ranges and may be fused: its own.
        if args or kwargs or getattr(self, "fused", None) is not None:
            return native(self, indices, *args, **kwargs)
        # A frozen reference model (DPO's ref_model) is in eval mode but traced inside the compiled training step.
        if not (self.training or mlx_training_patches_active()):
            return native(self, indices)
        values = _device_sharded_gather(self, indices)
        scale = getattr(self, "weight_scale", None)
        return values if scale is None else values * scale

    patched_call._unsloth_native = native
    _patch_method(sharded, "__call__", patched_call)
    _PATCHED_ARCHES.update(_QWEN4_NGRAM_ARCHES)


def _install_glm5_next_compile_patches():
    """Compile-safe glm5_next tower, video grid and merge (grid as host tuples)."""

    module = _try_import_module("mlx_vlm.models.glm5_next.glm5_next")
    vision_module = _try_import_module("mlx_vlm.models.glm5_next.vision")
    if module is None or vision_module is None:
        return
    # mlx-vlm 0.7.0 ships an older tower (no VisionAttention / _video_grid): stay eager.
    if not all(
        callable(getattr(owner, name, None))
        for owner, name in (
            (vision_module, "VisionAttention"),
            (vision_module, "_apply_rotary"),
            (getattr(vision_module, "VisionModel", None), "_rotary_embeddings"),
            (getattr(module, "Model", None), "_video_grid"),
            (module, "_replace_features"),
        )
    ):
        _VERIFIED_TRAINING_ARCHES.discard("glm5_next")
        _PATCHED_ARCHES.discard("glm5_next")
        return

    def patched_rotary_embeddings(self, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        merge = self.spatial_merge_size
        pos_ids = []
        for t, h, w in grid_spec:
            h_ids = mx.repeat(mx.arange(h)[:, None], w, axis=1)
            w_ids = mx.repeat(mx.arange(w)[None, :], h, axis=0)
            h_ids = h_ids.reshape(h // merge, merge, w // merge, merge)
            w_ids = w_ids.reshape(h // merge, merge, w // merge, merge)
            h_ids = h_ids.transpose(0, 2, 1, 3).flatten()
            w_ids = w_ids.transpose(0, 2, 1, 3).flatten()
            pos_ids.append(mx.tile(mx.stack([h_ids, w_ids], axis=-1), (t, 1)))

        pos_ids = mx.concatenate(pos_ids, axis=0)
        max_grid = max(max(h, w) for _, h, w in grid_spec)
        rotary = self.rotary_pos_emb(max_grid)[pos_ids].reshape(pos_ids.shape[0], -1)
        emb = mx.concatenate([rotary, rotary], axis=-1)
        return mx.cos(emb), mx.sin(emb)

    def patched_vision_call(self, hidden_states, grid_thw, output_hidden_states=None):
        import mlx.core as mx

        del output_hidden_states
        grid_spec = _grid_to_tuple(grid_thw)
        hidden_states = self.patch_embed(hidden_states)
        position_embeddings = self._rotary_embeddings(grid_spec)

        cu_seqlens = _build_cu_seqlens(grid_spec)

        for block in self.blocks:
            hidden_states = block(hidden_states, cu_seqlens, position_embeddings)

        hidden_states = self.post_layernorm(hidden_states)
        merge = self.spatial_merge_size
        hidden_states = hidden_states.reshape(-1, merge, merge, hidden_states.shape[-1])
        hidden_states = self.downsample(hidden_states).reshape(
            -1, self.config.out_hidden_size
        )
        return self.merger(hidden_states)

    def patched_video_grid(self, video_grid_thw):
        # Host rows, not upstream's array: the patched tower reads them back.
        flattened = []
        for t, h, w in _grid_to_tuple(video_grid_thw):
            flattened.extend([(1, h, w)] * t)
        return tuple(flattened)

    def patched_replace_features(inputs_embeds, positions, features, label):
        del label
        _raise_on_feature_count_mismatch(positions, features, inputs_embeds)
        merged, _ = _merge_sequence_mask_features(
            positions, features, inputs_embeds
        )
        return merged

    def patched_vision_attention(self, x, cu_seqlens, position_embeddings):
        import mlx.core as mx

        length = x.shape[0]
        qkv = self.qkv(x).reshape(length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.transpose(1, 0, 2, 3)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = vision_module._apply_rotary(q, k, *position_embeddings)
        q = q.transpose(1, 0, 2)[None]
        k = k.transpose(1, 0, 2)[None]
        v = v.transpose(1, 0, 2)[None]

        split_indices = _split_points(cu_seqlens)
        outputs = [
            mx.fast.scaled_dot_product_attention(
                q_chunk, k_chunk, v_chunk, scale=self.scale
            )
            for q_chunk, k_chunk, v_chunk in zip(
                mx.split(q, split_indices, axis=2),
                mx.split(k, split_indices, axis=2),
                mx.split(v, split_indices, axis=2),
            )
        ]
        out = mx.concatenate(outputs, axis=2)
        out = out.transpose(0, 2, 1, 3).reshape(length, -1)
        return self.proj(out)

    setattr(module, "_replace_features", patched_replace_features)
    _patch_method(vision_module.VisionAttention, "__call__", patched_vision_attention)
    _patch_method(vision_module.VisionModel, "_rotary_embeddings", patched_rotary_embeddings)
    _patch_method(vision_module.VisionModel, "__call__", patched_vision_call)
    _patch_method(module.Model, "_video_grid", patched_video_grid)
    _PATCHED_ARCHES.add("glm5_next")


def _paddleocr_vl_has_batched_vision(vision_module) -> bool:
    """Whether PaddleOCR-VL exposes its newer batched vision contract."""

    for class_name, method in (
        ("VisionModel", "_forward_same_grid_batch"),
        ("PaddleOCRVisionEmbeddings", "same_grid_batch"),
        ("PaddleOCRProjector", "same_grid_batch"),
    ):
        if callable(getattr(getattr(vision_module, class_name, None), method, None)):
            return True
    return False


def _install_paddleocr_vl_compile_patches():
    """Install compile-safe PaddleOCR-VL vision and embedding patches."""

    try:
        module = importlib.import_module("mlx_vlm.models.paddleocr_vl.paddleocr_vl")
        vision_module = importlib.import_module("mlx_vlm.models.paddleocr_vl.vision")
    except Exception:
        return

    if _paddleocr_vl_has_batched_vision(vision_module):
        _VERIFIED_TRAINING_ARCHES.discard("paddleocr_vl")
        _PATCHED_ARCHES.discard("paddleocr_vl")
        return

    InputEmbeddingsFeatures = module.InputEmbeddingsFeatures

    def patched_paddle_rotary(self, seqlen):
        import mlx.core as mx

        seqlen = int(seqlen) if not hasattr(seqlen, "item") else int(seqlen.item())
        inv_freq = 1.0 / (
            self.theta ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        seq = mx.arange(seqlen, dtype=inv_freq.dtype)
        return mx.outer(seq, inv_freq)

    def patched_paddle_embeddings(self, hidden_states, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        batch_size, sequence_len, channel, patch_size, _ = hidden_states.shape
        target_dtype = self.patch_embedding.weight.dtype
        hidden_states = hidden_states.reshape(batch_size * sequence_len, channel, patch_size, patch_size)
        hidden_states = hidden_states.transpose(0, 2, 3, 1)
        patch_embeds = self.patch_embedding(hidden_states).astype(target_dtype)
        patch_embeds = patch_embeds.transpose(0, 3, 1, 2)
        embeddings = patch_embeds.flatten(-2).squeeze(-1).reshape(batch_size, sequence_len, -1)

        start = 0
        flat_embeddings = embeddings.squeeze(0)
        chunks = []
        for t, h, w in grid_spec:
            end = start + int(t) * int(h) * int(w)
            image_embeddings = flat_embeddings[start:end, :]
            position_embedding = self.interpolate_pos_encoding(int(h), int(w))
            chunks.append(image_embeddings + position_embedding)
            start = end
        return mx.concatenate(chunks, axis=0)

    def patched_paddle_projector(self, x, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        split_sizes = [int(t) * int(h) * int(w) for t, h, w in grid_spec]
        split_indices = list(accumulate(split_sizes[:-1])) if len(split_sizes) > 1 else []
        x_chunks = mx.split(x, split_indices, axis=0) if split_indices else [x]

        processed_features = []
        for x_chunk, (t, h, w) in zip(x_chunks, grid_spec):
            x_chunk = self.pre_norm(x_chunk)
            d = x_chunk.shape[-1]
            h_block = int(h) // self.spatial_merge_size
            w_block = int(w) // self.spatial_merge_size

            x_chunk = x_chunk.reshape(
                int(t),
                h_block,
                self.spatial_merge_size,
                w_block,
                self.spatial_merge_size,
                d,
            )
            x_chunk = x_chunk.transpose(0, 1, 3, 2, 4, 5)
            x_chunk = x_chunk.reshape(
                int(t) * h_block * w_block,
                self.spatial_merge_size * self.spatial_merge_size * d,
            )

            hidden_states = self.linear_1(x_chunk)
            hidden_states = self.act(hidden_states)
            hidden_states = self.linear_2(hidden_states)
            processed_features.append(hidden_states)

        return mx.concatenate(processed_features, axis=0)

    def patched_paddle_attention(self, x, cu_seqlens, rotary_pos_emb=None):
        import mlx.core as mx

        seq_length = x.shape[0]
        qkv = (
            self.qkv(x).reshape(seq_length, 3, self.num_heads, -1).transpose(1, 0, 2, 3)
        )
        q, k, v = mx.split(qkv, 3)

        q = vision_module.apply_rotary_pos_emb_vision(mx.expand_dims(q, 0), rotary_pos_emb)[0]
        k = vision_module.apply_rotary_pos_emb_vision(mx.expand_dims(k, 0), rotary_pos_emb)[0]

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        split_indices = _split_points(cu_seqlens)
        q_splits = mx.split(q, split_indices, axis=2)
        k_splits = mx.split(k, split_indices, axis=2)
        v_splits = mx.split(v, split_indices, axis=2)

        outputs = []
        for q_chunk, k_chunk, v_chunk in zip(q_splits, k_splits, v_splits):
            outputs.append(
                mx.fast.scaled_dot_product_attention(
                    q_chunk, k_chunk, v_chunk, scale=self.scale, mask=None
                )
            )

        output = mx.concatenate(outputs, axis=2)
        output = output.transpose(0, 2, 1, 3).reshape(seq_length, -1)
        return self.out_proj(output)

    def patched_paddle_rot_pos_emb(self, grid_thw):
        import mlx.core as mx

        grid_spec = _grid_to_tuple(grid_thw)
        split_hids = []
        split_wids = []
        for t, h, w in grid_spec:
            image_pids = mx.arange(int(t) * int(h) * int(w)) % (int(h) * int(w))
            sample_hids = image_pids // int(w)
            sample_wids = image_pids % int(w)
            split_hids.append(sample_hids)
            split_wids.append(sample_wids)

        height_position_ids = mx.concatenate(split_hids, axis=0)
        width_position_ids = mx.concatenate(split_wids, axis=0)
        pos_ids = mx.stack([height_position_ids, width_position_ids], axis=-1)
        max_grid_size = max(max(int(h), int(w)) for _, h, w in grid_spec)
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb_full = rotary_pos_emb_full[pos_ids]
        return rotary_pos_emb_full.reshape(pos_ids.shape[0], -1)

    def patched_paddle_vision_call(self, hidden_states, grid_thw, output_hidden_states=None):

        grid_spec = _grid_to_tuple(grid_thw)
        hidden_states = self.embeddings(hidden_states, grid_spec)
        rotary_pos_emb = self.rot_pos_emb(grid_spec)
        cu_seqlens = _build_cu_seqlens(grid_spec)

        encoder_states = (hidden_states,) if output_hidden_states else None
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb
            )
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)

        hidden_states = self.post_layernorm(hidden_states)
        hidden_states = self.projector(hidden_states, grid_spec)
        return hidden_states

    def patched_paddle_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        image_grid_thw = kwargs.get("image_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        explicit_position_ids = kwargs.get("position_ids", None)
        grid_thw = image_grid_thw if image_grid_thw is not None else video_grid_thw

        if pixel_values is None:
            self.language_model._position_ids = None
            self.language_model._rope_deltas = None
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        dtype = self.visual.embeddings.patch_embedding.weight.dtype
        pixel_values = mx.array(pixel_values, dtype=dtype)
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        cached = kwargs.get("cached_image_features", None)
        hidden_states = (
            cached
            if cached is not None
            else self.visual(pixel_values, grid_thw, output_hidden_states=False)
        )
        final_inputs_embeds = self.merge_input_ids_with_image_features(
            self.config.image_token_id,
            self.config.video_token_id,
            hidden_states,
            inputs_embeds,
            input_ids,
        )

        self.language_model._position_ids = explicit_position_ids
        self.language_model._rope_deltas = None
        features = InputEmbeddingsFeatures(inputs_embeds=final_inputs_embeds)
        return _attach_position_ids(features, explicit_position_ids)

    _patch_method(vision_module.VisionRotaryEmbedding, "__call__", patched_paddle_rotary)
    _patch_method(vision_module.PaddleOCRVisionEmbeddings, "__call__", patched_paddle_embeddings)
    _patch_method(vision_module.PaddleOCRProjector, "__call__", patched_paddle_projector)
    _patch_method(vision_module.Attention, "__call__", patched_paddle_attention)
    _patch_method(vision_module.VisionModel, "rot_pos_emb", patched_paddle_rot_pos_emb)
    _patch_method(vision_module.VisionModel, "__call__", patched_paddle_vision_call)
    patched_paddle_get_input_embeddings._unsloth_static_vlm_metadata = (
        "image_grid_thw", "video_grid_thw",
    )
    _patch_method(module.Model, "get_input_embeddings", patched_paddle_get_input_embeddings)
    _PATCHED_ARCHES.add("paddleocr_vl")


def _install_qwen_like_image_merge_patches():
    """Patch qwen-style one-placeholder-per-image-segment merges with a shared helper; Qwen3 is excluded since it
    returns an extra broadcast mask and has its own deepstack plumbing."""

    for arch in sorted(_QWEN_LIKE_MERGE_ARCHES):
        module = _try_import_module(f"mlx_vlm.models.{arch}.{arch}")
        if module is None:
            continue
        if arch == "paddleocr_vl":
            vision_module = _try_import_module("mlx_vlm.models.paddleocr_vl.vision")
            if (
                vision_module is not None
                and _paddleocr_vl_has_batched_vision(vision_module)
            ):
                _VERIFIED_TRAINING_ARCHES.discard(arch)
                _PATCHED_ARCHES.discard(arch)
                continue
        model_cls = getattr(module, "Model", None)
        if (
            model_cls is None
            or getattr(model_cls, "merge_input_ids_with_image_features", None) is None
        ):
            continue
        _patch_staticmethod(
            model_cls,
            "merge_input_ids_with_image_features",
            _merge_special_token_features_only,
        )
        _PATCHED_ARCHES.add(arch)

    qwen3_module = _try_import_module("mlx_vlm.models.qwen3_vl.qwen3_vl")
    if qwen3_module is None:
        return

    def merge_qwen3(image_features, inputs_embeds, input_ids, image_token_index, video_token_index):
        outputs, mask = _merge_special_token_features(
            image_token_index,
            video_token_index,
            image_features,
            inputs_embeds,
            input_ids,
        )
        mask = mask.astype(bool)
        mask = importlib.import_module("mlx.core").broadcast_to(mask, inputs_embeds.shape)
        return outputs, mask

    qwen3_module.masked_scatter = _masked_scatter_no_numpy
    _patch_staticmethod(qwen3_module.Model, "merge_input_ids_with_image_features", merge_qwen3)
    _PATCHED_ARCHES.add("qwen3_vl")


def _install_qwen3_get_input_embeddings_patch():
    """Patch Qwen3-VL embeddings to expose compile-safe multimodal metadata."""

    module = _try_import_module("mlx_vlm.models.qwen3_vl.qwen3_vl")
    if module is None:
        return

    InputEmbeddingsFeatures = module.InputEmbeddingsFeatures

    def patched_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        image_grid_thw = kwargs.get("image_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        mask = kwargs.get("mask", None)
        grid_thw = image_grid_thw if image_grid_thw is not None else video_grid_thw

        if pixel_values is None:
            self.language_model._position_ids = None
            self.language_model._rope_deltas = None
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        pixel_values = pixel_values.astype(dtype)
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)

        cached = kwargs.get("cached_image_features", None)
        if cached is not None:
            hidden_states = cached
            deepstack_image_embeds = None
        else:
            hidden_states, deepstack_image_embeds = self.vision_tower(pixel_values, grid_thw)

        inputs_embeds, image_mask = self.merge_input_ids_with_image_features(
            hidden_states,
            inputs_embeds,
            input_ids,
            self.config.image_token_index,
            self.config.video_token_index,
        )

        if image_grid_thw is not None or video_grid_thw is not None:
            position_ids, rope_deltas = self.language_model.get_rope_index(
                input_ids, image_grid_thw, video_grid_thw, mask
            )
            self.language_model._position_ids = position_ids
            self.language_model._rope_deltas = rope_deltas

        return InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds,
            visual_pos_masks=image_mask[..., 0],
            deepstack_visual_embeds=deepstack_image_embeds,
        )

    _patch_method(module.Model, "get_input_embeddings", patched_get_input_embeddings)
    _PATCHED_ARCHES.add("qwen3_vl")


def _install_llama_pixtral_mistral_compile_patches():
    """Install compile-safe multimodal merge patches for llama-like families."""

    def merge_single_image_token_family(
        image_token_index, image_features, inputs_embeds, input_ids
    ):
        return _merge_special_token_features_only(
            image_token_index,
            None,
            image_features,
            inputs_embeds,
            input_ids,
        )

    for modname in ("mlx_vlm.models.pixtral.pixtral", "mlx_vlm.models.mistral3.mistral3"):
        try:
            module = importlib.import_module(modname)
        except Exception:
            continue
        _patch_staticmethod(
            module.Model,
            "merge_input_ids_with_image_features",
            merge_single_image_token_family,
        )
        _PATCHED_ARCHES.add(modname.split(".models.", 1)[1].split(".", 1)[0])

    try:
        llama4_module = importlib.import_module("mlx_vlm.models.llama4.llama4")
    except Exception:
        llama4_module = None

    def patched_single_image_prepare_inputs(self, image_features, inputs_embeds, input_ids):
        count = getattr(self, "_unsloth_legacy_image_token_count", None)
        if count is not None and image_features.size // image_features.shape[-1] != count * input_ids.shape[0]:
            raise ValueError("Unsloth MLX: legacy image feature count changed after token expansion.")
        return _merge_special_token_features_only(
            self.config.image_token_index,
            None,
            image_features,
            inputs_embeds,
            input_ids,
        )

    if llama4_module is not None:
        _patch_method(
            llama4_module.Model,
            "_prepare_inputs_for_multimodal",
            patched_single_image_prepare_inputs,
        )
        _PATCHED_ARCHES.add("llama4")

    try:
        mllama_module = importlib.import_module("mlx_vlm.models.mllama.mllama")
        mllama_vision_module = importlib.import_module("mlx_vlm.models.mllama.vision")
    except Exception:
        mllama_module = None
        mllama_vision_module = None

    if mllama_module is not None and mllama_vision_module is not None:
        def patched_mllama_prepare_cross_attention_mask(
            self,
            cross_attention_mask,
            num_vision_tokens,
        ):
            batch_size, text_total_length, *_ = cross_attention_mask.shape
            target_dtype = self.language_model.model.embed_tokens(mx.array([0])).dtype
            cross_attention_mask = mx.repeat(
                cross_attention_mask, num_vision_tokens, axis=3
            )
            cross_attention_mask = cross_attention_mask.reshape(
                batch_size, text_total_length, -1
            )
            cross_attention_mask = mx.expand_dims(
                cross_attention_mask.astype(target_dtype), 1
            )

            inverted_cross_attn_mask = 1.0 - cross_attention_mask
            fill_array = mx.full(
                inverted_cross_attn_mask.shape,
                -1e4 if target_dtype == mx.float16 else -1e9,
                dtype=target_dtype,
            )
            cross_attention_mask = mx.where(
                inverted_cross_attn_mask.astype(mx.bool_),
                fill_array,
                cross_attention_mask,
            )

            full_text_row_masked_out_mask = mx.any(
                cross_attention_mask != fill_array,
                axis=-1,
                keepdims=True,
            ).astype(target_dtype)
            cross_attention_mask = cross_attention_mask * full_text_row_masked_out_mask
            return cross_attention_mask, full_text_row_masked_out_mask

        def patched_mllama_vision_call(
            self,
            pixel_values,
            aspect_ratio_ids,
            aspect_ratio_mask,
        ):
            batch_size, num_concurrent_media, num_tiles, num_channels, height, width = (
                pixel_values.shape
            )
            aspect_ratio_ids = aspect_ratio_ids.reshape(
                batch_size * num_concurrent_media, -1
            )

            pixel_values = pixel_values.reshape(
                batch_size * num_concurrent_media * num_tiles,
                num_channels,
                height,
                width,
            )
            patch_embeds = self.patch_embedding(pixel_values.moveaxis(1, 3)).moveaxis(
                3, 1
            )
            hidden_state = patch_embeds.reshape(
                patch_embeds.shape[0], patch_embeds.shape[1], -1
            ).transpose(0, 2, 1)

            _, num_patches, dim = hidden_state.shape
            hidden_state = hidden_state.reshape(
                batch_size * num_concurrent_media, num_tiles, -1, dim
            )
            hidden_state = self.pre_tile_positional_embedding(
                hidden_state, aspect_ratio_ids
            )

            hidden_state = hidden_state.reshape(
                batch_size * num_concurrent_media * num_tiles, num_patches, dim
            )
            class_embedding = mx.broadcast_to(
                self.class_embedding,
                (batch_size * num_concurrent_media * num_tiles, 1, dim),
            ).astype(hidden_state.dtype)
            hidden_state = mx.concatenate([class_embedding, hidden_state], axis=1)
            num_patches += 1

            hidden_state = hidden_state.reshape(
                batch_size * num_concurrent_media, num_tiles, num_patches, dim
            )
            hidden_state = self.gated_positional_embedding(hidden_state, aspect_ratio_ids)
            hidden_state = self.layernorm_pre(hidden_state)

            num_padding_patches = (8 - (hidden_state.shape[-2] % 8)) % 8
            padding = [(0, 0), (0, 0), (0, num_padding_patches), (0, 0)]
            hidden_state = mx.pad(hidden_state, padding)
            slice_index = -num_padding_patches if num_padding_patches > 0 else None

            attention_mask = aspect_ratio_mask.reshape(
                batch_size * num_concurrent_media, -1
            )
            attention_mask = mllama_vision_module._prepare_aspect_ratio_attention_mask(
                aspect_ratio_mask=attention_mask,
                num_patches=self.num_patches,
                target_length=hidden_state.shape[2],
            ).astype(hidden_state.dtype)

            hidden_state = hidden_state.reshape(
                batch_size * num_concurrent_media, -1, self.hidden_size
            )
            output = self.transformer(hidden_state, attention_mask=attention_mask)
            hidden_state = self.layernorm_post(output[0])

            hidden_state = hidden_state.reshape(
                batch_size * num_concurrent_media,
                num_tiles,
                num_patches + num_padding_patches,
                self.hidden_size,
            )
            hidden_state = self.post_tile_positional_embedding(
                hidden_state, aspect_ratio_ids
            )
            hidden_state = hidden_state.reshape(
                batch_size * num_concurrent_media,
                num_tiles * (num_patches + num_padding_patches),
                self.hidden_size,
            )
            global_output = self.global_transformer(
                hidden_state, attention_mask=attention_mask
            )
            hidden_state = global_output[0]

            hidden_state = hidden_state.reshape(
                batch_size * num_concurrent_media,
                num_tiles,
                num_patches + num_padding_patches,
                dim,
            )
            hidden_state = hidden_state[:, :, :slice_index]
            hidden_state = hidden_state.reshape(
                batch_size, num_concurrent_media, num_tiles, num_patches, dim
            )

            intermediate_hidden_states = mx.stack(output[1], axis=-1)
            intermediate_hidden_states = intermediate_hidden_states[
                ..., self.intermediate_layers_indices
            ]
            intermediate_hidden_states = intermediate_hidden_states.reshape(
                batch_size * num_concurrent_media,
                num_tiles,
                num_patches + num_padding_patches,
                -1,
            )
            intermediate_hidden_states = intermediate_hidden_states[:, :, :slice_index]
            intermediate_hidden_states = intermediate_hidden_states.reshape(
                batch_size, num_concurrent_media, num_tiles, num_patches, -1
            )

            return mx.concatenate([hidden_state, intermediate_hidden_states], axis=-1)

        _patch_method(
            mllama_module.Model,
            "_prepare_cross_attention_mask",
            patched_mllama_prepare_cross_attention_mask,
        )
        _patch_method(
            mllama_vision_module.VisionModel,
            "__call__",
            patched_mllama_vision_call,
        )
        _PATCHED_ARCHES.add("mllama")

    for modname in ("mlx_vlm.models.llava_bunny.llava_bunny",):
        try:
            module = importlib.import_module(modname)
        except Exception:
            continue
        _patch_method(
            module.Model,
            "_prepare_inputs_for_multimodal",
            patched_single_image_prepare_inputs,
        )
        _PATCHED_ARCHES.add(modname.split(".models.", 1)[1].split(".", 1)[0])

    for modname in ("mlx_vlm.models.llava.llava", "mlx_vlm.models.aya_vision.aya_vision"):
        try:
            module = importlib.import_module(modname)
        except Exception:
            continue

        def patched_merge(self, image_features, inputs_embeds, input_ids):
            return _merge_special_token_features_only(
                self.config.image_token_index,
                None,
                image_features,
                inputs_embeds,
                input_ids,
            )

        _patch_method(module.Model, "_merge_input_ids_with_image_features", patched_merge)
        _PATCHED_ARCHES.add(modname.split(".models.", 1)[1].split(".", 1)[0])

    try:
        llava_next_module = importlib.import_module("mlx_vlm.models.llava_next.llava_next")
    except Exception:
        return

    def patched_llava_next_get_input_embeddings(
        self,
        input_ids=None,
        pixel_values=None,
        **kwargs,
    ):
        from mlx_vlm.models.base import InputEmbeddingsFeatures

        if pixel_values is None:
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        cached = kwargs.get("cached_image_features", None)
        if cached is not None:
            image_features = cached.astype(inputs_embeds.dtype)
        else:
            pixel_values_hwc = pixel_values[0].transpose(0, 2, 3, 1)
            *_, hidden_states = self.vision_tower(
                pixel_values_hwc, output_hidden_states=True
            )
            image_features = hidden_states[self.vision_feature_layer]
            if self.vision_feature_select_strategy == "default":
                image_features = image_features[:, 1:]
            elif self.vision_feature_select_strategy != "full":
                raise ValueError(
                    "Unexpected feature selection strategy: "
                    f"{self.vision_feature_select_strategy}"
                )

            image_features = self.multi_modal_projector(image_features)
            if self.image_newline is not None:
                newline = mx.broadcast_to(
                    self.image_newline[None, None, :],
                    image_features.shape,
                )
                image_features = mx.concatenate([image_features, newline], axis=0)
            image_features = image_features.astype(inputs_embeds.dtype)

        outputs = _merge_special_token_features_only(
            self.config.image_token_index,
            None,
            image_features,
            inputs_embeds,
            input_ids,
        )
        return InputEmbeddingsFeatures(inputs_embeds=outputs)

    def patched_llava_next_merge(self, image_features, inputs_embeds, input_ids):
        return _merge_special_token_features_only(
            self.config.image_token_index,
            None,
            image_features,
            inputs_embeds,
            input_ids,
        )

    _patch_method(
        llava_next_module.Model,
        "get_input_embeddings",
        patched_llava_next_get_input_embeddings,
    )
    _patch_method(
        llava_next_module.Model,
        "_merge_input_ids_with_image_features",
        patched_llava_next_merge,
    )
    _PATCHED_ARCHES.add("llava_next")


def _install_mistral4_compile_patches():
    """Install the Mistral4-specific attention backend compatibility patch."""

    try:
        module = importlib.import_module("mlx_vlm.models.mistral4.language")
    except Exception:
        return

    def patched_mistral4_attention(self, x, attn_scale, mask=None, cache=None):
        B, L, D = x.shape

        if self.q_lora_rank is None:
            q = self.q_proj(x)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))

        q = q.reshape(B, L, self.num_heads, self.qk_head_dim).transpose(0, 2, 1, 3)

        if self.qk_rope_head_dim > 0:
            q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
        else:
            q_nope = q
            q_pe = None

        compressed_kv = self.kv_a_proj_with_mqa(x)
        if self.qk_rope_head_dim > 0:
            compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
            k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        else:
            compressed_kv = compressed_kv[..., : self.kv_lora_rank]
            k_pe = None

        kv = self.kv_b_proj(self.kv_a_layernorm(compressed_kv))
        kv = kv.reshape(B, L, self.num_heads, -1).transpose(0, 2, 1, 3)
        k_nope, values = mx.split(kv, [self.qk_nope_head_dim], axis=-1)

        if self.qk_rope_head_dim > 0:
            if cache is not None:
                q_pe = self.rope(q_pe, offset=cache.offset)
                k_pe = self.rope(k_pe, offset=cache.offset)
                k_pe = mx.broadcast_to(
                    k_pe, k_nope.shape[:-1] + (self.qk_rope_head_dim,)
                )
                keys = mx.concatenate([k_nope, k_pe], axis=-1)
                keys, values = cache.update_and_fetch(keys, values)
            else:
                q_pe = self.rope(q_pe)
                k_pe = self.rope(k_pe)
                k_pe = mx.broadcast_to(
                    k_pe, k_nope.shape[:-1] + (self.qk_rope_head_dim,)
                )
                keys = mx.concatenate([k_nope, k_pe], axis=-1)
            queries = mx.concatenate([q_nope, q_pe], axis=-1)
        else:
            queries = q_nope
            keys = k_nope
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)

        queries = queries * attn_scale

        output = module.scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)

    _patch_method(module.Mistral4Attention, "__call__", patched_mistral4_attention)
    _PATCHED_ARCHES.add("mistral4")


def _gemma3n_language_contract(method):
    """Identify the installed Gemma3n cache and attention-mask contract."""

    try:
        source = inspect.getsource(method)
    except (OSError, TypeError):
        return None
    if (
        "cache[self.first_full_idx]" in source
        and "window_size=self.config.sliding_window" in source
        and ("raw_offset.max().item()" in source or "cache_position_offset(c0)" in source)
    ):
        return "current"
    return None


def _gemma3n_cache_offset(cache):
    """Absolute token progress for per-layer embedding slices, read from the public offset, since a rotating cache's private _idx wraps while offset does not."""

    raw_offset = next(
        (
            c.offset
            for c in (cache or [])
            if c is not None and hasattr(c, "offset")
        ),
        0,
    )
    if isinstance(raw_offset, mx.array):
        raw_offset = raw_offset.max() if raw_offset.ndim else raw_offset
        return int(raw_offset.item())
    return int(raw_offset)


def _install_gemma3n_compile_patches():
    """Install Gemma3n multiscale fusion and merge compatibility patches."""

    try:
        module = importlib.import_module("mlx_vlm.models.gemma3n.gemma3n")
        vision_module = importlib.import_module("mlx_vlm.models.gemma3n.vision")
        language_module = importlib.import_module("mlx_vlm.models.gemma3n.language")
        kernels_module = importlib.import_module("mlx_vlm.models.kernels")
    except Exception:
        return

    language_contract = _gemma3n_language_contract(language_module.Gemma3Model.__call__)
    if language_contract is None:
        _VERIFIED_TRAINING_ARCHES.discard("gemma3n")
        _PATCHED_ARCHES.discard("gemma3n")
        return

    def patched_merge_multimodal_and_text(
        inputs_embeds, features, special_modality_mask, modality="image"
    ):
        del modality
        features = features.astype(inputs_embeds.dtype)
        return _masked_scatter_no_numpy(inputs_embeds, special_modality_mask, features)

    def patched_msfa_call(self, inputs):
        import mlx.nn as nn

        inputs_nchw = [tensor.transpose(0, 3, 1, 2) for tensor in inputs]
        high_resolution = inputs_nchw[0].shape[-2:]
        resized_inputs = []

        for tensor in inputs_nchw:
            if any(dim < target for dim, target in zip(tensor.shape[-2:], high_resolution)):
                tensor = kernels_module._nearest_interpolate_mlx(
                    tensor, high_resolution[0], high_resolution[1]
                )
            resized_inputs.append(tensor)

        channel_cat_imgs = mx.concatenate(resized_inputs, axis=1)
        img = self.ffn(channel_cat_imgs.swapaxes(1, 3)).swapaxes(1, 3)

        if any(
            expected != actual
            for expected, actual in zip(high_resolution, self.output_resolution)
        ):
            if (
                high_resolution[0] % self.output_resolution[0] != 0
                or high_resolution[1] % self.output_resolution[1] != 0
            ):
                img = kernels_module._bicubic_interpolate_mlx(
                    img,
                    self.output_resolution[0],
                    self.output_resolution[1],
                )
            else:
                h_strides = high_resolution[0] // self.output_resolution[0]
                w_strides = high_resolution[1] // self.output_resolution[1]
                img = nn.AvgPool2d(
                    kernel_size=(h_strides, w_strides),
                    stride=(h_strides, w_strides),
                )(img.swapaxes(1, 3))
            img = self.norm(img) if self.noskip else img

        return img

    def _safe_branch_magnitude(x):
        # AltUp RMS rescaling squares hidden states; finite fp16 activations can overflow `x ** 2`, so the magnitude is computed in float32.
        return (mx.mean(x.astype(mx.float32) ** 2, axis=-1, keepdims=True) ** 0.5)

    def patched_gemma3model_call(
        self,
        inputs=None,
        inputs_embeds=None,
        mask=None,
        cache=None,
        **kwargs,
    ):
        min_scale = mx.array(mx.finfo(mx.float32).eps, dtype=mx.float32)
        per_layer_inputs = kwargs.pop("per_layer_inputs", None)
        n_to_process = kwargs.pop("n_to_process", None)

        if inputs_embeds is None:
            h = self.embed_tokens(inputs) * (self.hidden_size**0.5)
        else:
            h = inputs_embeds

        if per_layer_inputs is None and inputs is not None:
            per_layer_inputs = self.get_per_layer_inputs(inputs)
        elif per_layer_inputs is not None:
            target_len = n_to_process if n_to_process is not None else h.shape[1]
            if target_len != h.shape[1]:
                target_len = h.shape[1]

            cache_offset = _gemma3n_cache_offset(cache)
            max_start = max(per_layer_inputs.shape[1] - target_len, 0)
            start = min(cache_offset, max_start)
            per_layer_inputs = per_layer_inputs[:, start : start + target_len]

        per_layer_inputs = self.project_per_layer_inputs(h, per_layer_inputs)

        if cache is None:
            cache = [None] * len(self.layers)

        if mask is None:
            full_mask = language_module.create_attention_mask(
                h,
                cache[self.first_full_idx],
            )
            sliding_window_mask = language_module.create_attention_mask(
                h,
                cache[self.first_sliding_idx],
                window_size=self.config.sliding_window,
            )
        h0 = h

        target_magnitude = _safe_branch_magnitude(h0)

        h_list = [h0]
        h_list.extend([proj(h0) for proj in self.altup_projections])
        h = mx.stack(h_list, axis=0)
        mags = _safe_branch_magnitude(h[1:])
        scale = target_magnitude / mx.maximum(mags, min_scale)
        h = mx.concatenate([h[:1], h[1:] * scale.astype(h.dtype)], axis=0)

        for i, layer in enumerate(self.layers):
            per_layer_input = per_layer_inputs[:, :, i, :]

            is_global = self.config.layer_types[i] == "full_attention"

            local_mask = mask
            if mask is None and is_global:
                local_mask = full_mask
            elif mask is None:
                local_mask = sliding_window_mask

            h = layer(
                h,
                local_mask,
                cache[self.layer_idx_to_cache_idx[i]],
                per_layer_input,
            )

        target_magnitude = _safe_branch_magnitude(h[0])
        head = h[:1]
        tail = [proj(h[i + 1]) for i, proj in enumerate(self.altup_unembed_projections)]
        tail = mx.stack(tail, axis=0)
        mags = _safe_branch_magnitude(tail)
        scale = target_magnitude / mx.maximum(mags, min_scale)
        h = mx.concatenate([head, tail * scale.astype(tail.dtype)], axis=0)

        h = mx.mean(h, axis=0)
        return self.norm(h)

    module.masked_scatter = _masked_scatter_no_numpy
    _patch_staticmethod(
        module.Model,
        "merge_multimodal_and_text",
        patched_merge_multimodal_and_text,
    )
    _patch_method(
        vision_module.MobileNetV5MultiScaleFusionAdapter,
        "__call__",
        patched_msfa_call,
    )
    _patch_method(
        language_module.Gemma3Model,
        "__call__",
        patched_gemma3model_call,
    )
    _PATCHED_ARCHES.add("gemma3n")


def _valid_first_sort_key(valid_flat, rows):
    # The position term keeps keys distinct; MLX argsort is not guaranteed stable.
    import mlx.core as mx

    return (~valid_flat).astype(mx.int32) * rows + mx.arange(rows)


def _static_shape_prefix_rows(features, valid_mask):
    """Reorder valid rows first; `masked_scatter` never reads past them."""
    import mlx.core as mx

    rows = features.shape[0] * features.shape[1]
    flat = features.reshape(rows, features.shape[-1])
    order = mx.argsort(_valid_first_sort_key(valid_mask.reshape(rows), rows))
    return mx.take(flat, order, axis=0)


def _install_gemma4_unified_compile_patches():
    module = _try_import_module("mlx_vlm.models.gemma4_unified.gemma4_unified")
    if module is None:
        return
    module._compact_prefix_rows = _static_shape_prefix_rows

    model_cls = getattr(module, "Model", None)
    original_call = getattr(model_cls, "__call__", None)
    if original_call is not None and "mm_token_type_ids" not in _safe_getsource(original_call):

        def patched_call(self, input_ids=None, pixel_values=None, mask=None, cache=None, **kwargs):
            # Upstream drops `mm_token_type_ids`; generation (calling the LM directly) keeps it.
            features = self.get_input_embeddings(
                input_ids=input_ids, pixel_values=pixel_values, **kwargs,
            )
            lm_kwargs = {
                k: kwargs[k]
                for k in (
                    "capture_layer_ids", "hidden_sink", "shared_kv_sink", "return_hidden",
                    "return_shared_kv", "logits_to_keep", "mm_token_type_ids",
                )
                if k in kwargs
            }
            return self.language_model(
                None,
                cache=cache,
                inputs_embeds=features.inputs_embeds,
                mask=mask,
                per_layer_inputs=features.per_layer_inputs,
                **lm_kwargs,
            )

        _patch_method(model_cls, "__call__", patched_call)

    original_update = model_cls._update_chunked_prefill_mode

    def patched_update_chunked_prefill_mode(self, input_ids=None, **kwargs):
        # Skip `.item()` syncs; `BatchGenerator` reads the language model flag, so restore the config default.
        if getattr(self, "training", False):
            self.no_chunked_prefill = self._base_no_chunked_prefill
            self.language_model.no_chunked_prefill = self._base_no_chunked_prefill
            return
        return original_update(self, input_ids=input_ids, **kwargs)

    _patch_method(
        model_cls,
        "_update_chunked_prefill_mode",
        patched_update_chunked_prefill_mode,
    )
    _PATCHED_ARCHES.add("gemma4_unified")


def _install_gemma4_compile_patches():
    """Vision overlay on sliding layers only, no host read (upstream's raises under mx.compile)."""

    language_module = _try_import_module("mlx_vlm.models.gemma4.language")
    text_model_cls = getattr(language_module, "Gemma4TextModel", None)
    original_make_masks = getattr(text_model_cls, "_make_masks", None)
    if original_make_masks is None:
        return
    from .utils import _PADDING_FREE_LAYOUT, _SharedKVSlot

    def patched_make_masks(self, h, cache, mm_token_type_ids=None):
        masks = original_make_masks(self, h, cache, None)
        layout = _PADDING_FREE_LAYOUT.get()  # a flat stream's mixers still attend over padded rows
        n = h.shape[1] if layout is None else layout.span
        if (
            getattr(self.config, "use_bidirectional_attention", None) != "vision"
            or mm_token_type_ids is None
            or n <= 1
        ):
            return masks
        positions = mx.arange(n)
        # Transformers bounds only past keys (kv > q - window): image tokens may look ahead.
        in_window = positions[None] > positions[:, None] - self.window_size
        if any(c is not None and not isinstance(c, _SharedKVSlot) for c in cache):
            # Upstream owns offsets/padding; its overlay skips the window and wrongly covers full layers.
            overlaid = original_make_masks(self, h, cache, mm_token_type_ids)
            return [
                (
                    sliding & in_window
                    if isinstance(sliding, mx.array) and sliding.shape[-2:] == (n, n)
                    else sliding
                )
                if layer.layer_type == "sliding_attention"
                else mask
                for layer, sliding, mask in zip(self.layers, overlaid, masks)
            ]
        sliding = in_window & self._apply_blockwise_bidirectional_overlay(
            language_module.create_causal_mask(n),
            mm_token_type_ids,
        )
        return [
            sliding if layer.layer_type == "sliding_attention" else mask
            for layer, mask in zip(self.layers, masks)
        ]

    _patch_method(text_model_cls, "_make_masks", patched_make_masks)
    _PATCHED_ARCHES.add("gemma4")


def _install_deepseek_ocr_compile_patches():
    """Install DeepSeek OCR compile patches for SAM/projector/image merging."""

    try:
        deepseekocr_module = importlib.import_module("mlx_vlm.models.deepseekocr.deepseekocr")
        sam_module = importlib.import_module("mlx_vlm.models.deepseekocr.sam")
        kernels_module = importlib.import_module("mlx_vlm.models.kernels")
    except Exception:
        deepseekocr_module = None

    if deepseekocr_module is not None:
        InputEmbeddingsFeatures = deepseekocr_module.InputEmbeddingsFeatures
        vision_module = importlib.import_module("mlx_vlm.models.deepseekocr.vision")

        def patched_get_abs_pos_sam(abs_pos, tgt_size):
            dtype = abs_pos.dtype
            src_size = abs_pos.shape[1]
            if src_size == tgt_size:
                return abs_pos
            old_pos_embed = abs_pos.transpose(0, 3, 1, 2).astype(mx.float32)
            new_pos_embed = kernels_module._bicubic_interpolate_mlx(
                old_pos_embed, tgt_size, tgt_size, antialias=True
            ).astype(dtype)
            return new_pos_embed.transpose(0, 2, 3, 1)

        def patched_deepseekocr_abs_pos(self, abs_pos, tgt_size):
            dtype = abs_pos.dtype
            abs_pos_new = mx.squeeze(abs_pos, axis=0)
            cls_token, old_pos_embed = abs_pos_new[:1], abs_pos_new[1:]
            src_size = int((abs_pos_new.shape[0] - 1) ** 0.5)
            tgt_tokens = max(int(tgt_size) - 1, 0)
            tgt_size_2d = int(tgt_tokens**0.5)

            if src_size == tgt_size_2d:
                return mx.expand_dims(abs_pos_new[: tgt_tokens + 1], axis=0)

            old_pos_embed = old_pos_embed.reshape(1, src_size, src_size, -1).transpose(
                0, 3, 1, 2
            )
            new_pos_embed = kernels_module._bicubic_interpolate_mlx(
                old_pos_embed.astype(mx.float32), tgt_size_2d, tgt_size_2d
            ).astype(dtype)
            new_pos_embed = new_pos_embed.transpose(0, 2, 3, 1).reshape(
                tgt_size_2d * tgt_size_2d, -1
            )
            vision_pos_embed = mx.concatenate([cls_token, new_pos_embed], axis=0)
            return mx.expand_dims(vision_pos_embed, axis=0)

        def patched_deepseekocr_projector(self, x):
            if self.config.projector_config.projector_type == "downsample_mlp_gelu":
                x = _downsample_square_tokens(
                    x, self.config.projector_config.downsample_ratio
                )

            if self.config.projector_config.projector_type == "linear":
                x = self.layers(x)
            else:
                for layer in self.layers:
                    x = layer(x)
            return x

        def patched_deepseekocr_init(self, config):
            import mlx.nn as nn

            nn.Module.__init__(self)
            self.config = config
            self.vision_model = deepseekocr_module.VisionModel(config.vision_config)
            sam_config = getattr(config, "sam_config", deepseekocr_module.SAMViTConfig())
            self.sam_model = deepseekocr_module.SAMEncoder(
                img_size=sam_config.image_size,
                patch_size=sam_config.patch_size,
                embed_dim=sam_config.width,
                depth=sam_config.layers,
                num_heads=sam_config.heads,
                window_size=sam_config.window_size,
                global_attn_indexes=sam_config.global_attn_indexes,
                final_out_chans=getattr(sam_config, "final_out_chans", 1024),
            )
            self.language_model = deepseekocr_module.LanguageModel(config.text_config)
            self.projector = deepseekocr_module.MlpProjector(config)

            self.tile_tag = config.tile_tag
            self.global_view_pos = config.global_view_pos
            embed_std = 1 / mx.sqrt(
                mx.array(config.projector_config.n_embed, dtype=mx.float32)
            )
            if self.tile_tag == "2D":
                self.image_newline = mx.array(
                    mx.random.normal((config.projector_config.n_embed,)) * embed_std
                )
                self.view_separator = mx.array(
                    mx.random.normal((config.projector_config.n_embed,)) * embed_std
                )
            else:
                raise ValueError(
                    f"Only 2D tile_tag is supported currently, got: {self.tile_tag}"
                )

        def patched_deepseekocr_get_input_embeddings(
            self,
            input_ids=None,
            pixel_values=None,
            images_spatial_crop=None,
            images_seq_mask=None,
            **kwargs,
        ):
            del kwargs
            input_embeds = self.language_model.model.embed_tokens(input_ids)

            if pixel_values is None:
                return InputEmbeddingsFeatures(inputs_embeds=input_embeds)

            all_patches = pixel_values[0]
            all_image_ori = pixel_values[1]
            seq_features = []
            patch_idx = 0

            for image_idx, crop_shape in enumerate(() if images_spatial_crop is None else images_spatial_crop):
                width_crop_num, height_crop_num = (int(crop_shape[0]), int(crop_shape[1]))
                has_crops = width_crop_num > 1 or height_crop_num > 1
                num_patches = width_crop_num * height_crop_num if has_crops else 0
                patches = (
                    all_patches[patch_idx : patch_idx + num_patches]
                    if num_patches > 0
                    else None
                )
                patch_idx += num_patches
                image_ori = all_image_ori[image_idx : image_idx + 1]

                if patches is not None and patches.shape[0] > 0:
                    local_features_1 = self.sam_model(patches.transpose(0, 2, 3, 1))
                    local_features_2 = self.vision_model(
                        patches.transpose(0, 2, 3, 1), patch_embeds=local_features_1
                    )
                    local_features = mx.concatenate(
                        (
                            local_features_2[:, 1:],
                            local_features_1.flatten(start_axis=1, end_axis=2),
                        ),
                        axis=-1,
                    )
                    local_features = self.projector(local_features)

                    global_features_1 = self.sam_model(image_ori.transpose(0, 2, 3, 1))
                    global_features_2 = self.vision_model(
                        image_ori.transpose(0, 2, 3, 1), global_features_1
                    )
                    global_features = mx.concatenate(
                        (
                            global_features_2[:, 1:],
                            global_features_1.flatten(start_axis=1, end_axis=2),
                        ),
                        axis=-1,
                    )
                    global_features = self.projector(global_features)[0]

                    hw, n_dim = global_features.shape
                    h = w = int(hw**0.5)
                    _, hw2, n_dim2 = local_features.shape
                    h2 = w2 = int(hw2**0.5)

                    global_features = global_features.reshape(h, w, n_dim)
                    global_features = mx.concatenate(
                        [
                            global_features,
                            mx.broadcast_to(self.image_newline[None, None, :], (h, 1, n_dim)),
                        ],
                        axis=1,
                    ).reshape(-1, n_dim)

                    local_features = (
                        local_features.reshape(
                            height_crop_num, width_crop_num, h2, w2, n_dim2
                        )
                        .transpose(0, 2, 1, 3, 4)
                        .reshape(height_crop_num * h2, width_crop_num * w2, n_dim2)
                    )
                    local_features = mx.concatenate(
                        [
                            local_features,
                            mx.broadcast_to(
                                self.image_newline[None, None, :],
                                (height_crop_num * h2, 1, n_dim2),
                            ),
                        ],
                        axis=1,
                    ).reshape(-1, n_dim2)
                    seq_features.append(
                        mx.concatenate(
                            [local_features, global_features, self.view_separator[None, :]],
                            axis=0,
                        )
                    )
                else:
                    global_features_1 = self.sam_model(image_ori.transpose(0, 2, 3, 1))
                    global_features_2 = self.vision_model(
                        image_ori.transpose(0, 2, 3, 1), global_features_1
                    )
                    global_features = mx.concatenate(
                        (
                            global_features_2[:, 1:],
                            global_features_1.flatten(start_axis=1, end_axis=2),
                        ),
                        axis=-1,
                    )
                    global_features = self.projector(global_features)[0]
                    hw, n_dim = global_features.shape
                    h = w = int(hw**0.5)
                    global_features = global_features.reshape(h, w, n_dim)
                    global_features = mx.concatenate(
                        [
                            global_features,
                            mx.broadcast_to(self.image_newline[None, None, :], (h, 1, n_dim)),
                        ],
                        axis=1,
                    ).reshape(-1, n_dim)
                    seq_features.append(
                        mx.concatenate([global_features, self.view_separator[None, :]], axis=0)
                    )

            if seq_features and images_seq_mask is not None:
                merged_features = mx.concatenate(seq_features, axis=0)
                input_embeds, _ = _merge_sequence_mask_features(
                    images_seq_mask,
                    merged_features,
                    input_embeds,
                )

            return InputEmbeddingsFeatures(inputs_embeds=input_embeds)

        patched_deepseekocr_get_input_embeddings._unsloth_static_vlm_metadata = ("images_spatial_crop",)
        _patch_method(
            deepseekocr_module.Model,
            "get_input_embeddings",
            patched_deepseekocr_get_input_embeddings,
        )
        _patch_method(deepseekocr_module.Model, "__init__", patched_deepseekocr_init)
        _patch_method(deepseekocr_module.MlpProjector, "__call__", patched_deepseekocr_projector)
        _patch_method(vision_module.VisionEmbeddings, "_get_abs_pos", patched_deepseekocr_abs_pos)
        sam_module.get_abs_pos_sam = patched_get_abs_pos_sam
        _PATCHED_ARCHES.add("deepseekocr")

    try:
        deepseekocr2_module = importlib.import_module("mlx_vlm.models.deepseekocr_2.deepseekocr_2")
    except Exception:
        return

    InputEmbeddingsFeatures2 = deepseekocr2_module.InputEmbeddingsFeatures

    def patched_deepseekocr2_init(self, config):
        import mlx.nn as nn

        nn.Module.__init__(self)
        self.config = config
        self.vision_model = deepseekocr2_module.VisionModel(config.vision_config)
        sam_config = getattr(config, "sam_config", deepseekocr2_module.SAMViTConfig())
        self.sam_model = deepseekocr2_module.SAMEncoder(
            img_size=sam_config.image_size,
            patch_size=sam_config.patch_size,
            embed_dim=sam_config.width,
            depth=sam_config.layers,
            num_heads=sam_config.heads,
            window_size=sam_config.window_size,
            global_attn_indexes=sam_config.global_attn_indexes,
            final_out_chans=getattr(sam_config, "final_out_chans", 896),
        )
        self.language_model = deepseekocr2_module.LanguageModel(config.text_config)
        self.projector = deepseekocr2_module.MlpProjector(config)

        self.tile_tag = config.tile_tag
        self.global_view_pos = config.global_view_pos
        if self.tile_tag == "2D":
            self.view_separator = mx.zeros((config.projector_config.n_embed,))
        else:
            raise ValueError(
                f"Only 2D tile_tag is supported currently, got: {self.tile_tag}"
            )

    def patched_deepseekocr2_get_input_embeddings(
        self,
        input_ids=None,
        pixel_values=None,
        images_spatial_crop=None,
        images_seq_mask=None,
        **kwargs,
    ):
        del kwargs
        input_embeds = self.language_model.model.embed_tokens(input_ids)

        if pixel_values is None:
            return InputEmbeddingsFeatures2(inputs_embeds=input_embeds)

        if isinstance(pixel_values, (list, tuple)):
            patches, global_images = pixel_values
        else:
            patches = None
            global_images = pixel_values

        seq_features = []
        patch_offset = 0
        for idx in range(input_ids.shape[0]):
            all_features = []
            rows, cols = (1, 1)
            if images_spatial_crop is not None and idx < len(images_spatial_crop):
                rows, cols = (
                    int(images_spatial_crop[idx][0]),
                    int(images_spatial_crop[idx][1]),
                )
            num_patches = rows * cols if (rows > 1 or cols > 1) else 0
            sample_patches = None
            if patches is not None and num_patches > 0:
                sample_patches = patches[patch_offset : patch_offset + num_patches]
                patch_offset += num_patches

            if sample_patches is not None and sample_patches.shape[0] > 0:
                for patch_idx in range(sample_patches.shape[0]):
                    patch = sample_patches[patch_idx : patch_idx + 1]
                    patch_hwc = patch.transpose(0, 2, 3, 1)
                    sam_features = self.sam_model(patch_hwc)
                    vision_features = self.vision_model(patch_hwc, sam_features)
                    all_features.append(self.projector(vision_features)[0])

            global_image = global_images[idx : idx + 1]
            global_hwc = global_image.transpose(0, 2, 3, 1)
            sam_features = self.sam_model(global_hwc)
            global_features = self.vision_model(global_hwc, sam_features)
            all_features.append(self.projector(global_features)[0])
            all_features.append(self.view_separator[None, :])
            seq_features.append(mx.concatenate(all_features, axis=0))

        if seq_features and images_seq_mask is not None:
            merged_features = mx.concatenate(seq_features, axis=0)
            input_embeds, _ = _merge_sequence_mask_features(
                images_seq_mask,
                merged_features,
                input_embeds,
            )

        return InputEmbeddingsFeatures2(inputs_embeds=input_embeds)

    patched_deepseekocr2_get_input_embeddings._unsloth_static_vlm_metadata = ("images_spatial_crop",)
    _patch_method(
        deepseekocr2_module.Model,
        "get_input_embeddings",
        patched_deepseekocr2_get_input_embeddings,
    )
    _patch_method(deepseekocr2_module.Model, "__init__", patched_deepseekocr2_init)
    _PATCHED_ARCHES.add("deepseekocr_2")


def _install_masked_scatter_multimodal_patches():
    """Patch `masked_scatter` implementations that rely on host-side mutation."""

    for arch in sorted(_MASKED_SCATTER_PATCH_ARCHES):
        module = _try_import_module(f"mlx_vlm.models.{arch}.{arch}")
        if module is None:
            continue
        if getattr(module, "masked_scatter", None) is None:
            continue
        setattr(module, "masked_scatter", _masked_scatter_no_numpy)
        _PATCHED_ARCHES.add(arch)


def _install_idefics_family_compile_patches():
    """Patch Idefics-family image filtering and merges for compile; the shared issue is Python-side padded-image filtering and placeholder merging."""

    def patched_prepare_inputs_for_multimodal(self, image_features, inputs_embeds, input_ids):
        special_image_mask = input_ids == self.config.image_token_index
        outputs, _ = _merge_sequence_mask_features(
            special_image_mask,
            image_features,
            inputs_embeds,
        )
        return outputs

    def patched_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        import mlx.core as mx
        from mlx_vlm.models.base import InputEmbeddingsFeatures

        pixel_attention_mask = kwargs.get("pixel_attention_mask", None)

        if pixel_values is None:
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.embed_tokens(input_ids)
            )

        inputs_embeds = self.language_model.embed_tokens(input_ids)

        batch_size, num_images, num_channels, height, width = pixel_values.shape
        flat_pixel_values = pixel_values.reshape(
            batch_size * num_images, num_channels, height, width
        )

        if pixel_attention_mask is None:
            pixel_attention_mask = mx.ones(
                (batch_size * num_images, height, width),
                dtype=mx.bool_,
            )
        else:
            pixel_attention_mask = pixel_attention_mask.reshape(
                batch_size * num_images, height, width
            ).astype(mx.bool_)

        patch_size = self.config.vision_config.patch_size
        patches_h = height // patch_size
        patches_w = width // patch_size
        reshaped = pixel_attention_mask[
            :, : patches_h * patch_size, : patches_w * patch_size
        ]
        reshaped = reshaped.reshape(
            batch_size * num_images, patches_h, patch_size, patches_w, patch_size
        )
        reshaped = reshaped.transpose(0, 1, 3, 2, 4)
        patch_attention_mask = reshaped.sum(axis=(-1, -2)) > 0

        cached = kwargs.get("cached_image_features", None)
        if cached is not None:
            image_features = cached
        else:
            pooler_output, *_ = self.vision_model(
                flat_pixel_values.transpose(0, 2, 3, 1),
                patch_attention_mask=patch_attention_mask,
                output_hidden_states=True,
            )
            image_features = self.connector(pooler_output.astype(flat_pixel_values.dtype))

        final_inputs_embeds = self._prepare_inputs_for_multimodal(
            image_features,
            inputs_embeds,
            input_ids,
        )
        return InputEmbeddingsFeatures(inputs_embeds=final_inputs_embeds)

    for arch in sorted(_IDEFICS_SHARED_PATCH_ARCHES):
        module = _try_import_module(f"mlx_vlm.models.{arch}.{arch}")
        if module is None:
            continue
        model_cls = getattr(module, "Model", None)
        if model_cls is None:
            continue
        _patch_method(
            model_cls,
            "_prepare_inputs_for_multimodal",
            patched_prepare_inputs_for_multimodal,
        )
        if getattr(model_cls, "get_input_embeddings", None) is not None:
            _patch_method(model_cls, "get_input_embeddings", patched_get_input_embeddings)
        _PATCHED_ARCHES.add(arch)

    smol_module = _try_import_module("mlx_vlm.models.smolvlm.smolvlm")
    if smol_module is None:
        return

    _patch_method(
        smol_module.Model,
        "_prepare_inputs_for_multimodal",
        patched_prepare_inputs_for_multimodal,
    )
    _PATCHED_ARCHES.add("smolvlm")


def _install_negative_image_placeholder_patches():
    """Install Phi-3 vision patches for negative placeholder-token flows."""

    phi3_module = _try_import_module("mlx_vlm.models.phi3_v.phi3_v")
    phi3_vision_module = _try_import_module("mlx_vlm.models.phi3_v.vision")
    if phi3_module is None or phi3_vision_module is None:
        return

    def patched_phi3_get_input_embeddings(
        self,
        inputs,
        pixel_values=None,
        **kwargs,
    ):
        from mlx_vlm.models.base import InputEmbeddingsFeatures

        image_sizes = kwargs.get("image_sizes", None)
        positions = kwargs.get("image_positions", None)
        positions = _positions_to_tuple(positions)

        if not positions:
            inputs_np = np.asarray(inputs)
            positions = _positions_to_tuple(np.argwhere(inputs_np < 0))

        inputs_embeds = self.model.embed_tokens(inputs)
        negative_mask = inputs < 0

        if pixel_values is None:
            return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

        cached = kwargs.get("cached_image_features", None)
        if cached is not None:
            outputs, _ = _merge_sequence_mask_features(
                negative_mask,
                cached,
                inputs_embeds,
            )
            return InputEmbeddingsFeatures(inputs_embeds=outputs)

        if pixel_values.dtype != inputs_embeds.dtype:
            pixel_values = pixel_values.astype(inputs_embeds.dtype)

        outputs = self.model.vision_embed_tokens(
            pixel_values,
            inputs_embeds,
            image_sizes,
            positions,
        )
        return InputEmbeddingsFeatures(inputs_embeds=outputs)

    def patched_phi3_vision_call(
        self,
        img_embeds,
        txt_embeds=None,
        img_sizes=None,
        positions=None,
        output_hidden_states=None,
    ):
        if output_hidden_states:
            return self.img_processor.vision_model(
                img_embeds, output_hidden_states=output_hidden_states
            )

        batch_size = img_embeds.shape[0]
        image_sizes = tuple(
            (height // 336, width // 336)
            for height, width in _size_pairs_to_tuple(img_sizes)
        )
        positions = _positions_to_tuple(positions)
        if not image_sizes or not positions:
            return txt_embeds

        img_features = self.img_processor.vision_model(
            img_embeds.reshape(-1, *img_embeds.shape[2:]).transpose(0, 2, 3, 1), True
        )[-1][-2][:, 1:]
        img_features = img_features.reshape(batch_size, -1, *img_features.shape[1:])
        channels = self.image_dim_out
        patch_hw = int(img_features.shape[2] ** 0.5)
        target_dtype = txt_embeds.dtype
        position_index = 0

        for batch_idx in range(batch_size):
            tiles_h, tiles_w = image_sizes[batch_idx]
            num_tiles = tiles_h * tiles_w

            def reshape_and_concatenate(img, shape, tile_shape):
                return mx.concatenate(
                    [
                        img.reshape(shape)
                        .transpose(0, 1, 3, 2, 4, 5)
                        .reshape(tile_shape),
                        mx.tile(self.sub_GN, (1, tile_shape[1], 1, 1)),
                    ],
                    axis=2,
                ).reshape(1, -1, 4 * channels)

            global_image = reshape_and_concatenate(
                img_features[batch_idx : batch_idx + 1, :1],
                (1, patch_hw // 2, 2, patch_hw // 2, 2, channels),
                (1, patch_hw // 2, patch_hw // 2, 4 * channels),
            )
            sub_image = reshape_and_concatenate(
                img_features[batch_idx, 1 : num_tiles + 1],
                (num_tiles, patch_hw // 2, 2, patch_hw // 2, 2, channels),
                (1, tiles_h * 12, tiles_w * 12, 4 * channels),
            )
            outputs = mx.concatenate([sub_image, self.glb_GN, global_image], axis=1)
            for layer in self.img_projection:
                outputs = layer(outputs)

            token_count = int((tiles_h * tiles_w + 1) * 144 + 1 + (tiles_h + 1) * 12)
            text_batch_idx, start_idx = positions[position_index]
            txt_embeds[text_batch_idx, start_idx : start_idx + token_count, :] = outputs[
                0
            ].astype(target_dtype)
            position_index += token_count

        return txt_embeds

    patched_phi3_get_input_embeddings._unsloth_static_vlm_metadata = ("image_sizes",)
    _patch_method(phi3_module.Model, "get_input_embeddings", patched_phi3_get_input_embeddings)
    _patch_method(phi3_vision_module.VisionModel, "__call__", patched_phi3_vision_call)
    _PATCHED_ARCHES.add("phi3_v")


def _install_expanded_image_placeholder_patches():
    """Install placeholder-expansion patches for repeated image-token families."""

    module = _try_import_module("mlx_vlm.models.multi_modality.multi_modality")
    vision_module = _try_import_module("mlx_vlm.models.multi_modality.vision")
    if module is None or vision_module is None:
        return

    def patched_fast_gelu(self, input):
        return (
            0.5
            * input
            * (
                1.0
                + mx.tanh(
                    0.7978845608028654 * (input + 0.044715 * (input**3))
                )
            )
        ).astype(input.dtype)

    def patched_get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        from mlx_vlm.models.base import InputEmbeddingsFeatures

        if pixel_values is None:
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        cached = kwargs.get("cached_image_features", None)
        if cached is not None:
            image_features = cached
        else:
            if self.config.vision_config.cls == "HybridVisionTower":
                hidden_states = self.vision_model(
                    pixel_values.transpose(0, 2, 3, 1), output_hidden_states=True
                )
            else:
                hidden_states, _, _ = self.vision_model(
                    pixel_values.transpose(0, 2, 3, 1), output_hidden_states=True
                )
            image_features = self.aligner(hidden_states)

        outputs = _merge_special_token_features_only(
            self.config.image_token_index,
            None,
            image_features,
            inputs_embeds,
            input_ids,
        )
        return InputEmbeddingsFeatures(inputs_embeds=outputs)

    _patch_method(vision_module.FastGELUActivation, "__call__", patched_fast_gelu)
    _patch_method(module.Model, "get_input_embeddings", patched_get_input_embeddings)
    _PATCHED_ARCHES.add("multi_modality")


def _install_phi4_multimodal_patches():
    """Install Phi-4 multimodal span and resize patches."""

    def patch_siglip_resize(module):
        interpolate_module = importlib.import_module("mlx_vlm.models.interpolate")
        # mlx-vlm 0.7.12 resizes channels-last with PyTorch's triangle filter, through differentiable ops when training.
        resize_nhwc = vars(module).get("resize_bilinear_nhwc")
        takes_training = resize_nhwc is not None and "training" in inspect.signature(resize_nhwc).parameters

        def patched_resize_positional_embeddings(positional_embeddings, spatial_shapes, max_length, *, training=False):
            spatial_shapes = _size_pairs_to_tuple(spatial_shapes)
            embed_dim = positional_embeddings.shape[-1]
            source_dtype = positional_embeddings.dtype
            if resize_nhwc is None:
                pos_emb = positional_embeddings.transpose(2, 0, 1)[None, :]
            else:
                pos_emb = positional_embeddings[None].astype(mx.float32)
            outputs = []
            for height, width in spatial_shapes:
                if resize_nhwc is not None:
                    resized = resize_nhwc(
                        pos_emb,
                        (height, width),
                        align_corners=False,
                        antialias=True,
                        **({"training": training} if takes_training else {}),
                    ).reshape(height * width, embed_dim)
                else:
                    resized = interpolate_module.resize_bilinear(
                        pos_emb,
                        (height, width),
                        align_corners=False,
                        antialias=True,
                    )
                    resized = resized.reshape(embed_dim, height * width).transpose(1, 0)
                if height * width < max_length:
                    padding = mx.broadcast_to(
                        resized[0:1],
                        (max_length - (height * width), embed_dim),
                    )
                    resized = mx.concatenate([resized, padding], axis=0)
                outputs.append(resized[:max_length].astype(source_dtype))
            return mx.stack(outputs)

        _patch_staticmethod(
            module.VisionEmbeddings,
            "resize_positional_embeddings",
            patched_resize_positional_embeddings,
        )

    try:
        phi4_siglip_module = importlib.import_module("mlx_vlm.models.phi4_siglip.phi4_siglip")
        phi4_siglip_vision_module = importlib.import_module("mlx_vlm.models.phi4_siglip.vision")
    except Exception:
        phi4_siglip_module = None
        phi4_siglip_vision_module = None

    if phi4_siglip_module is not None and phi4_siglip_vision_module is not None:
        patch_siglip_resize(phi4_siglip_vision_module)

        def patched_phi4_siglip_get_input_embeddings(self, inputs, pixel_values=None, **kwargs):
            from mlx_vlm.models.base import InputEmbeddingsFeatures

            spatial_shapes = _size_pairs_to_tuple(kwargs.get("spatial_shapes", None))
            pixel_valid_lengths = _lengths_to_tuple(kwargs.get("pixel_valid_lengths", None))
            inputs_embeds = self.language_model.model.embed_tokens(inputs)
            if pixel_values is None:
                return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

            encoder_outputs, _, _ = self.vision_tower(
                pixel_values,
                output_hidden_states=True,
                spatial_shapes=spatial_shapes,
            )
            hidden_states = encoder_outputs[self.config.mm_vision_select_layer]

            image_features_list = []
            if pixel_valid_lengths is None:
                pixel_attention_mask = kwargs.get("pixel_attention_mask", None)
                if pixel_attention_mask is not None:
                    pixel_valid_lengths = _lengths_to_tuple(
                        np.asarray(pixel_attention_mask).astype(np.int32).sum(axis=1)
                    )
            if pixel_valid_lengths is not None:
                for img_idx, valid_len in enumerate(pixel_valid_lengths):
                    image_features_list.append(
                        self.mm_projector(hidden_states[img_idx, :valid_len, :])
                    )
            else:
                for img_idx in range(hidden_states.shape[0]):
                    image_features_list.append(self.mm_projector(hidden_states[img_idx]))

            merged_features = mx.concatenate(image_features_list, axis=0)
            outputs, _ = _merge_sequence_mask_features(
                inputs == -200,
                merged_features,
                inputs_embeds,
            )
            return InputEmbeddingsFeatures(inputs_embeds=outputs)

        patched_phi4_siglip_get_input_embeddings._unsloth_static_vlm_metadata = ("spatial_shapes",)
        _patch_method(
            phi4_siglip_module.Model,
            "get_input_embeddings",
            patched_phi4_siglip_get_input_embeddings,
        )
        _PATCHED_ARCHES.add("phi4_siglip")

    try:
        phi4mm_module = importlib.import_module("mlx_vlm.models.phi4mm.phi4mm")
        phi4mm_vision_module = importlib.import_module("mlx_vlm.models.phi4mm.vision")
    except Exception:
        return

    patch_siglip_resize(phi4mm_vision_module)

    def patched_phi4mm_vision_tower_call(
        self,
        pixel_values,
        pixel_attention_mask=None,
        spatial_shapes=None,
    ):
        _, _, hidden_states = self.vision_tower(
            pixel_values,
            spatial_shapes=spatial_shapes,
            pixel_attention_mask=pixel_attention_mask,
            output_hidden_states=True,
        )
        selected = hidden_states[self.select_layer]
        if spatial_shapes is not None:
            features = []
            for idx, (height, width) in enumerate(_size_pairs_to_tuple(spatial_shapes)):
                num_valid = int(height) * int(width)
                features.append(selected[idx, :num_valid])
            return features
        return selected

    def patched_phi4mm_get_input_embeddings(self, input_ids, pixel_values=None, **kwargs):
        from mlx_vlm.models.base import InputEmbeddingsFeatures

        input_audio_embeds = kwargs.get("input_audio_embeds", None)
        audio_embed_sizes = _lengths_to_tuple(kwargs.get("audio_embed_sizes", None))
        audio_attention_mask = kwargs.get("audio_attention_mask", None)
        spatial_shapes = _size_pairs_to_tuple(kwargs.get("spatial_shapes", None))
        pixel_attention_mask = kwargs.get("pixel_attention_mask", None)

        has_images = pixel_values is not None
        has_audio = input_audio_embeds is not None and input_audio_embeds.size > 0
        # Text alone runs on the base weights, as the reference does; upstream skips the switch and keeps the last input's.
        self.set_modality(has_image=has_images, has_audio=has_audio)

        if not has_images and not has_audio:
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        image_features = None
        if has_images:
            cached = kwargs.get("cached_image_features", None)
            if cached is not None:
                image_features = cached
            else:
                image_features = self.vision_tower(
                    pixel_values,
                    pixel_attention_mask,
                    spatial_shapes,
                )
                image_features = self.apply_mm_projector(image_features)

        audio_features = None
        if has_audio:
            encoded_audio, _ = self.audio_encoder(
                input_audio_embeds, audio_attention_mask
            )
            audio_features = self.audio_projection(encoded_audio, mode="speech")

        safe_input_ids = input_ids
        if has_images:
            safe_input_ids = mx.where(
                safe_input_ids == self.config.image_token_index,
                mx.array(0),
                safe_input_ids,
            )
        if has_audio:
            safe_input_ids = mx.where(
                safe_input_ids == self.config.audio_token_index,
                mx.array(0),
                safe_input_ids,
            )
        text_embeds = self.language_model.model.embed_tokens(safe_input_ids)

        outputs = text_embeds
        if has_images:
            if isinstance(image_features, list):
                image_features = mx.concatenate(image_features, axis=0)
            outputs, _ = _merge_sequence_mask_features(
                input_ids == self.config.image_token_index,
                image_features,
                outputs,
            )
        if has_audio:
            audio_chunks = []
            if audio_embed_sizes is not None:
                for idx, embed_size in enumerate(audio_embed_sizes):
                    audio_chunks.append(audio_features[idx, : int(embed_size)])
            else:
                audio_chunks.append(audio_features.reshape((-1, audio_features.shape[-1])))
            merged_audio = mx.concatenate(audio_chunks, axis=0)
            outputs, _ = _merge_sequence_mask_features(
                input_ids == self.config.audio_token_index,
                merged_audio,
                outputs,
            )
        return InputEmbeddingsFeatures(inputs_embeds=outputs)

    def patched_phi4mm_set_weight_by_key(self, key, value):
        # `set_modality` swaps the decoder between its vision and speech weights; under a LoRA adapter the wrapped linear computes.
        *parents, name = key.split(".")
        target = self
        for part in parents:
            target = target[int(part)] if part.isdigit() else getattr(target, part)
        if "lora_a" in target and "linear" in target:
            target = target.linear
        setattr(target, name, value)

    _patch_method(phi4mm_vision_module.VisionTower, "__call__", patched_phi4mm_vision_tower_call)
    _patch_method(phi4mm_module.Model, "_set_weight_by_key", patched_phi4mm_set_weight_by_key)
    patched_phi4mm_get_input_embeddings._unsloth_static_vlm_metadata = ("spatial_shapes",)
    _patch_method(phi4mm_module.Model, "get_input_embeddings", patched_phi4mm_get_input_embeddings)
    _PATCHED_ARCHES.add("phi4mm")


@lru_cache(maxsize=1)
def list_compile_pattern_bundles() -> tuple[CompilePatternBundle, ...]:
    """Shared compile patch registry and entrypoint for new compile patterns; matchers should prefer source traits over hardcoded architecture lists."""

    return (
        CompilePatternBundle(
            name="qwen_like_image_merge",
            description="Shared image-token merge patches for qwen-like VLM families.",
            matcher=lambda arch, report: (
                arch in {"glm_ocr", "paddleocr_vl", "qwen2_vl", "qwen2_5_vl", "qwen3_vl"}
                or (
                    (arch.startswith("qwen") or arch in {"glm_ocr", "paddleocr_vl"})
                    and "qwen_like_image_merge" in report.pattern_traits
                )
            ),
            primitive_names=("compile_safe_feature_merge", "compile_safe_masked_scatter"),
            adapter_name="qwen_like_merge",
            protocol_names=("multimodal_merge", "masked_scatter"),
            runtime_primitive_names=("qwen_like_image_merge_runtime",),
        ),
        CompilePatternBundle(
            name="qwen2_vision_windowing",
            description="Qwen2.5-VL vision/window/position patch set.",
            matcher=lambda arch, report: (
                arch == "qwen2_5_vl"
                or (arch.startswith("qwen2") and "qwen2_vision_windowing" in report.pattern_traits)
            ),
            primitive_names=(
                "segmented_vision_attention",
                "vision_metadata_normalization",
                "explicit_position_plumbing",
                "cached_image_feature_plumbing",
                "dtype_normalization",
            ),
            adapter_name="qwen_like_merge",
            protocol_names=("vision_attention", "position_primitives", "cached_image_features"),
            runtime_primitive_names=("qwen2_vision_windowing_runtime",),
        ),
        CompilePatternBundle(
            name="qwen3_family_multimodal",
            description="Qwen3 VL family merge, deepstack, and vision patch set.",
            matcher=lambda arch, report: (
                arch in {"qwen3_vl", "qwen3_5", "qwen3_5_moe", "prism_hadamard_qwen35"}
                or (arch.startswith("qwen3") and "qwen3_deepstack_multimodal" in report.pattern_traits)
            ),
            primitive_names=(
                "compile_safe_feature_merge",
                "compile_safe_masked_scatter",
                "segmented_vision_attention",
                "vision_metadata_normalization",
                "explicit_position_plumbing",
                "cached_image_feature_plumbing",
                "dtype_normalization",
            ),
            adapter_name="qwen3_deepstack",
            protocol_names=(
                "multimodal_merge",
                "masked_scatter",
                "vision_attention",
                "position_primitives",
                "cached_image_features",
                "deepstack_process",
            ),
            runtime_primitive_names=("qwen3_family_multimodal_runtime",),
        ),
        CompilePatternBundle(
            name="single_image_token_merge",
            description="Single-image-token merge patch set for llama/pixtral/mistral wrappers.",
            matcher=lambda arch, report: (
                arch in {"aya_vision", "llama4", "llava", "mistral3", "pixtral"}
                or (
                    arch.startswith(("aya", "llama", "llava", "mistral", "pixtral"))
                    and "single_image_token_merge" in report.pattern_traits
                )
            ),
            primitive_names=("compile_safe_feature_merge", "cached_image_feature_plumbing"),
            adapter_name="single_image_token",
            protocol_names=("multimodal_merge", "cached_image_features"),
            runtime_primitive_names=("single_image_token_merge_runtime",),
        ),
        CompilePatternBundle(
            name="mistral4_attention_backend",
            description="Mistral4 backend attention fix for compile-safe zero-RoPE cases.",
            matcher=lambda arch, report: (
                arch == "mistral4"
                or (arch.startswith("mistral4") and "mistral4_attention_backend" in report.pattern_traits)
            ),
            primitive_names=("segmented_vision_attention", "dtype_normalization"),
            adapter_name="mistral_attention_family",
            protocol_names=("vision_attention",),
            runtime_primitive_names=("mistral4_attention_backend_runtime",),
        ),
        CompilePatternBundle(
            name="gemma3n_multiscale_fusion",
            description="Gemma3n multiscale fusion and merge patch set.",
            matcher=lambda arch, report: (
                arch == "gemma3n" or "gemma3n_multiscale_fusion" in report.pattern_traits
            ),
            primitive_names=(
                "compile_safe_masked_scatter",
                "vision_metadata_normalization",
                "dtype_normalization",
            ),
            adapter_name="gemma_vision_family",
            protocol_names=("masked_scatter", "multimodal_merge"),
            runtime_primitive_names=("gemma3n_multiscale_fusion_runtime",),
        ),
        CompilePatternBundle(
            name="deepseek_ocr_multimodal",
            description="DeepSeek OCR SAM/projector/input-embedding patch set.",
            matcher=lambda arch, report: (
                arch in {"deepseekocr", "deepseekocr_2"}
                or (
                    arch.startswith("deepseekocr")
                    and "deepseek_ocr_multimodal" in report.pattern_traits
                )
            ),
            primitive_names=(
                "compile_safe_feature_merge",
                "segmented_vision_attention",
                "vision_metadata_normalization",
                "cached_image_feature_plumbing",
                "dtype_normalization",
            ),
            adapter_name="ocr_projector_family",
            protocol_names=("multimodal_merge", "vision_attention", "cached_image_features"),
            runtime_primitive_names=("deepseek_ocr_multimodal_runtime",),
        ),
        CompilePatternBundle(
            name="gemma4_unified_multimodal",
            description="Gemma 4 unified padded-feature compaction, chunked-prefill bookkeeping, and image token types handed to the text model.",
            matcher=lambda arch, report: arch == "gemma4_unified",
            primitive_names=(
                "static_shape_feature_compaction",
                "training_prefill_mode_bypass",
            ),
            adapter_name="gemma_vision_family",
            protocol_names=("multimodal_merge",),
            runtime_primitive_names=("gemma4_unified_multimodal_runtime",),
        ),
        CompilePatternBundle(
            name="gemma4_vision_masks",
            description="Gemma 4 vision attention masks as the reference builds them (overlay on sliding layers only), without a host read in cache-free forwards.",
            matcher=lambda arch, report: arch == "gemma4",
            primitive_names=("presence_check_bypass",),
            runtime_primitive_names=("gemma4_vision_masks_runtime",),
        ),
        CompilePatternBundle(
            name="masked_scatter_multimodal",
            description="Shared compile-safe flattened masked-scatter replacement.",
            matcher=lambda arch, report: (
                arch in {"gemma3", "idefics2", "idefics3"}
                or "masked_scatter_multimodal" in report.pattern_traits
            ),
            primitive_names=("compile_safe_masked_scatter",),
            protocol_names=("masked_scatter",),
            runtime_primitive_names=("masked_scatter_multimodal_runtime",),
        ),
        CompilePatternBundle(
            name="padded_image_filtering",
            description="Shared compile-safe replacement for Python-side padded image filtering.",
            matcher=lambda arch, report: (
                arch in {"idefics2", "idefics3", "smolvlm"}
                or "padded_image_filtering" in report.pattern_traits
            ),
            primitive_names=(
                "padded_image_filtering",
                "compile_safe_feature_merge",
                "cached_image_feature_plumbing",
            ),
            adapter_name="idefics_family",
            protocol_names=("padded_image_filtering", "multimodal_merge", "cached_image_features"),
            runtime_primitive_names=("padded_image_filtering_runtime",),
        ),
        CompilePatternBundle(
            name="negative_image_placeholders",
            description="Compile-safe eager metadata path for negative image placeholder families.",
            matcher=lambda arch, report: (
                arch == "phi3_v" or "negative_image_placeholders" in report.pattern_traits
            ),
            primitive_names=(
                "vision_metadata_normalization",
                "compile_safe_feature_merge",
                "cached_image_feature_plumbing",
            ),
            adapter_name="phi_placeholder_family",
            protocol_names=("placeholder_expansion", "multimodal_merge", "cached_image_features"),
            runtime_primitive_names=("negative_image_placeholders_runtime",),
        ),
        CompilePatternBundle(
            name="expanded_image_placeholders",
            description="Compile-safe eager placeholder expansion for repeated image-token families.",
            matcher=lambda arch, report: (
                arch == "multi_modality"
                or "expanded_image_placeholders" in report.pattern_traits
            ),
            primitive_names=("compile_safe_feature_merge", "cached_image_feature_plumbing"),
            adapter_name="phi_placeholder_family",
            protocol_names=("placeholder_expansion", "multimodal_merge", "cached_image_features"),
            runtime_primitive_names=("expanded_image_placeholders_runtime",),
        ),
        CompilePatternBundle(
            name="phi4_multimodal_spans",
            description="Phi4 multimodal patch set for SigLIP2 vision and expanded image/audio spans.",
            matcher=lambda arch, report: (
                arch in {"phi4_siglip", "phi4mm"}
                or "phi4_multimodal_spans" in report.pattern_traits
            ),
            primitive_names=(
                "vision_metadata_normalization",
                "compile_safe_feature_merge",
                "cached_image_feature_plumbing",
                "dtype_normalization",
            ),
            adapter_name="phi_placeholder_family",
            protocol_names=("placeholder_expansion", "multimodal_merge", "cached_image_features"),
            runtime_primitive_names=("phi4_multimodal_spans_runtime",),
        ),
        CompilePatternBundle(
            name="dots_ocr_vision_compile",
            description="dots_ocr vision grid-metadata and merge compile patch set.",
            matcher=lambda arch, report: arch == "dots_ocr",
            primitive_names=(
                "vision_metadata_normalization",
                "compile_safe_feature_merge",
                "segmented_vision_attention",
            ),
            runtime_primitive_names=("dots_ocr_vision_compile_runtime",),
        ),
        CompilePatternBundle(
            name="grid_metadata_vision_compile",
            description="Vision grid-metadata compile patch set for towers that read the grid on the host.",
            matcher=lambda arch, report: arch
            in {"muse_glimmer", "minimax_m3_vl", "kimi_k3"},
            primitive_names=(
                "vision_metadata_normalization",
                "compile_safe_feature_merge",
                "segmented_vision_attention",
            ),
            runtime_primitive_names=(
                "muse_glimmer_vision_compile_runtime",
                "kimi_k3_vision_compile_runtime",
                "minimax_m3_vl_vision_compile_runtime",
            ),
        ),
        CompilePatternBundle(
            name="ernie4_5_moe_vl_vision_compile",
            description="ernie4_5_moe_vl vision, resampler and merge compile patch set.",
            matcher=lambda arch, report: arch == "ernie4_5_moe_vl",
            primitive_names=(
                "vision_metadata_normalization",
                "compile_safe_feature_merge",
                "segmented_vision_attention",
            ),
            runtime_primitive_names=("ernie4_5_moe_vl_vision_compile_runtime",),
        ),
        CompilePatternBundle(
            name="glm4v_vision_compile",
            description="glm4v / glm4v_moe vision grid-metadata, merge and position compile patch set.",
            matcher=lambda arch, report: arch in {"glm4v", "glm4v_moe"},
            primitive_names=(
                "vision_metadata_normalization",
                "compile_safe_feature_merge",
                "segmented_vision_attention",
                "explicit_position_plumbing",
            ),
            runtime_primitive_names=(
                "glm4v_vision_compile_runtime",
                "glm4v_moe_vision_compile_runtime",
            ),
        ),
        CompilePatternBundle(
            name="qwen4_exp_ngram_compile",
            description="qwen4_exp per-layer n-gram table gathered on device while training.",
            matcher=lambda arch, report: arch in _QWEN4_NGRAM_ARCHES,
            primitive_names=("device_sharded_gather",),
            runtime_primitive_names=("qwen4_exp_ngram_compile_runtime",),
        ),
        CompilePatternBundle(
            name="glm5_next_vision_compile",
            description="glm5_next vision grid-metadata compile patch set.",
            matcher=lambda arch, report: arch == "glm5_next",
            primitive_names=(
                "vision_metadata_normalization",
                "compile_safe_feature_merge",
                "segmented_vision_attention",
            ),
            runtime_primitive_names=("glm5_next_vision_compile_runtime",),
        ),
        CompilePatternBundle(
            name="glm_ocr_vision_compile",
            description="GLM OCR vision/merge compile patch set.",
            matcher=lambda arch, report: arch == "glm_ocr",
            primitive_names=(
                "segmented_vision_attention",
                "vision_metadata_normalization",
                "explicit_position_plumbing",
                "cached_image_feature_plumbing",
                "dtype_normalization",
            ),
            adapter_name="ocr_projector_family",
            protocol_names=("vision_attention", "multimodal_merge", "cached_image_features"),
            runtime_primitive_names=("glm_ocr_vision_compile_runtime",),
        ),
        CompilePatternBundle(
            name="paddleocr_vl_multimodal",
            description="PaddleOCR-VL vision/projector/input-embedding compile patch set.",
            matcher=lambda arch, report: arch == "paddleocr_vl",
            primitive_names=(
                "segmented_vision_attention",
                "vision_metadata_normalization",
                "explicit_position_plumbing",
                "cached_image_feature_plumbing",
                "dtype_normalization",
            ),
            adapter_name="ocr_projector_family",
            protocol_names=("vision_attention", "multimodal_merge", "cached_image_features"),
            runtime_primitive_names=("paddleocr_vl_multimodal_runtime",),
        ),
    )


def _matching_pattern_bundle_names(
    arch: str,
    report: MLXVLMTraitReport | None = None,
) -> tuple[str, ...]:
    """Return bundle names whose matchers apply to one architecture report."""

    report = report or build_compile_trait_reports().get(arch)
    if report is None:
        return ()
    return tuple(
        bundle.name
        for bundle in list_compile_pattern_bundles()
        if bundle.matcher(arch, report)
    )


def _matching_pattern_bundles(
    arch: str,
    report: MLXVLMTraitReport | None = None,
) -> tuple[CompilePatternBundle, ...]:
    """Return full bundle objects whose matchers apply to one architecture."""

    report = report or build_compile_trait_reports().get(arch)
    if report is None:
        return ()
    return tuple(
        bundle
        for bundle in list_compile_pattern_bundles()
        if bundle.matcher(arch, report)
    )


def _resolve_compile_patch_plan(bundle: CompilePatternBundle) -> CompilePatchPlan:
    """Lower one declarative bundle into the runtime plan we actually execute."""

    return CompilePatchPlan(
        bundle_name=bundle.name,
        adapter_name=bundle.adapter_name,
        protocol_names=bundle.protocol_names,
        semantic_primitives=bundle.primitive_names,
        runtime_primitives=bundle.runtime_primitive_names or bundle.primitive_names,
    )


def _runtime_patch_primitive_installers() -> dict[str, Callable[[], None]]:
    """Runtime primitive executor registry: small semantic units composed by bundle plans, so installation no longer
    dispatches on architecture-local installer names."""

    return {
        "qwen_like_image_merge_runtime": _install_qwen_like_image_merge_patches,
        "qwen2_vision_windowing_runtime": lambda: (
            _install_qwen2_compile_patches(),
            _install_qwen2_5_compile_patches(),
        ),
        "qwen3_family_multimodal_runtime": _install_qwen3_family_compile_patches,
        "single_image_token_merge_runtime": _install_llama_pixtral_mistral_compile_patches,
        "mistral4_attention_backend_runtime": _install_mistral4_compile_patches,
        "gemma3n_multiscale_fusion_runtime": _install_gemma3n_compile_patches,
        "gemma4_unified_multimodal_runtime": _install_gemma4_unified_compile_patches,
        "gemma4_vision_masks_runtime": _install_gemma4_compile_patches,
        "deepseek_ocr_multimodal_runtime": _install_deepseek_ocr_compile_patches,
        "masked_scatter_multimodal_runtime": _install_masked_scatter_multimodal_patches,
        "padded_image_filtering_runtime": _install_idefics_family_compile_patches,
        "negative_image_placeholders_runtime": _install_negative_image_placeholder_patches,
        "expanded_image_placeholders_runtime": _install_expanded_image_placeholder_patches,
        "phi4_multimodal_spans_runtime": _install_phi4_multimodal_patches,
        "dots_ocr_vision_compile_runtime": _install_dots_ocr_compile_patches,
        "kimi_k3_vision_compile_runtime": _install_kimi_k3_compile_patches,
        "muse_glimmer_vision_compile_runtime": _install_muse_glimmer_compile_patches,
        "minimax_m3_vl_vision_compile_runtime": _install_minimax_m3_vl_compile_patches,
        "ernie4_5_moe_vl_vision_compile_runtime": _install_ernie4_5_moe_vl_compile_patches,
        "glm4v_vision_compile_runtime": partial(_install_glm4v_family_compile_patches, "glm4v"),
        "glm4v_moe_vision_compile_runtime": partial(
            _install_glm4v_family_compile_patches, "glm4v_moe"
        ),
        "glm5_next_vision_compile_runtime": _install_glm5_next_compile_patches,
        "qwen4_exp_ngram_compile_runtime": _install_qwen4_exp_compile_patches,
        "glm_ocr_vision_compile_runtime": _install_glm_ocr_compile_patches,
        "paddleocr_vl_multimodal_runtime": _install_paddleocr_vl_compile_patches,
    }


def _apply_compile_patch_plan(plan: CompilePatchPlan) -> None:
    """Generic executor for one resolved runtime patch plan; new families usually need only registry updates (trait matcher, bundle adapter, runtime primitives)."""

    executors = _runtime_patch_primitive_installers()
    for primitive_name in plan.runtime_primitives:
        executor = executors.get(primitive_name)
        if executor is None:
            raise KeyError(
                f"Unsloth: unknown MLX compile runtime primitive {primitive_name!r} "
                f"for bundle {plan.bundle_name!r}"
            )
        executor()


def trace_patch_bindings(model_or_arch) -> tuple[tuple[str, str, str, str], ...]:
    """Concrete runtime patch bindings for one arch: which class and method names were monkey-patched, a lower-level
    view than trace_compile_application, for diffing upstream."""

    arch = model_or_arch if isinstance(model_or_arch, str) else get_model_architecture(model_or_arch)
    if not arch:
        return ()
    arch_token = f"mlx_vlm.models.{arch}"
    return tuple(
        sorted(
            binding
            for binding in _PATCH_BINDINGS
            if arch_token in binding[1]
        )
    )


def explain_compile_failure(model_or_arch, compile_error=None) -> str:
    """Summarize why compile support is missing or fragile for a family."""

    decision = resolve_training_compile(model_or_arch)
    patchability = validate_compile_patchability(model_or_arch)
    lines = [
        f"arch={patchability.arch}",
        f"decision={'enabled' if decision.enabled else 'disabled'}",
        f"decision_reason={decision.reason}",
    ]
    if compile_error is not None:
        lines.append(f"compile_error={compile_error}")
    if patchability.matched_bundles:
        lines.append("matched_bundles=" + ",".join(patchability.matched_bundles))
    if patchability.direct_protocols:
        lines.append("direct_protocols=" + ",".join(patchability.direct_protocols))
    if patchability.inferred_protocols:
        lines.append("inferred_protocols=" + ",".join(patchability.inferred_protocols))
    if patchability.satisfied_protocols:
        lines.append("satisfied_protocols=" + ",".join(patchability.satisfied_protocols))
    if patchability.missing_protocols:
        lines.append("missing_protocols=" + ",".join(patchability.missing_protocols))
    if patchability.blockers:
        lines.append("blockers=" + "; ".join(patchability.blockers))
    bindings = trace_patch_bindings(model_or_arch)
    if bindings:
        lines.append(
            "patch_bindings="
            + ", ".join(f"{class_name}.{method_name}" for _, _, class_name, method_name in bindings[:12])
        )
    similar = find_similar_compile_families(model_or_arch, verified_only=True)
    if similar:
        lines.append(
            "similar_verified="
            + ", ".join(f"{arch}:{score:.2f}" for arch, score, _ in similar[:3])
        )
    return "\n".join(lines)


def diff_patchability(model_or_arch_a, model_or_arch_b) -> dict[str, Any]:
    """Compare compile patchability between two families or loaded models."""

    left = validate_compile_patchability(model_or_arch_a)
    right = validate_compile_patchability(model_or_arch_b)
    return {
        "left_arch": left.arch,
        "right_arch": right.arch,
        "left_bundles": left.matched_bundles,
        "right_bundles": right.matched_bundles,
        "left_direct_protocols": left.direct_protocols,
        "right_direct_protocols": right.direct_protocols,
        "left_inferred_protocols": left.inferred_protocols,
        "right_inferred_protocols": right.inferred_protocols,
        "left_protocols": left.satisfied_protocols,
        "right_protocols": right.satisfied_protocols,
        "only_left_protocols": tuple(sorted(set(left.satisfied_protocols) - set(right.satisfied_protocols))),
        "only_right_protocols": tuple(sorted(set(right.satisfied_protocols) - set(left.satisfied_protocols))),
        "left_missing_protocols": left.missing_protocols,
        "right_missing_protocols": right.missing_protocols,
        "left_blockers": left.blockers,
        "right_blockers": right.blockers,
    }


def trace_compile_application(
    model_or_arch,
    *,
    policy: MLXVLMCompilePolicy | None = None,
    args=None,
) -> CompileTraceReport:
    """Return a machine-readable trace of compile support and patch selection."""

    qualification = get_compile_qualification(model_or_arch)
    report = get_compile_trait_report(model_or_arch)
    decision = resolve_training_compile(model_or_arch, policy=policy, args=args)
    arch = decision.arch
    patch_mode = decision.patch_mode
    backend_arches = tuple(
        report.backend_arches if report is not None else ()
    )
    bundles = _matching_pattern_bundles(arch, report)
    patchability = validate_compile_patchability(model_or_arch if not isinstance(model_or_arch, str) else arch)
    matched_bundle_names = tuple(bundle.name for bundle in bundles)
    installed_bundles = tuple(
        bundle.name for bundle in bundles if bundle.name in _PATCHED_PATTERN_BUNDLES
    ) if patch_mode == "patched" else ()
    primitive_names = []
    runtime_primitive_names = []
    adapter_names = list(_adapter_names_for_arch(arch, report))
    for bundle in bundles:
        primitive_names.extend(bundle.primitive_names)
        runtime_primitive_names.extend(bundle.runtime_primitive_names or bundle.primitive_names)
        if bundle.adapter_name is not None:
            adapter_names.append(bundle.adapter_name)

    if patch_mode == "patched" and "safe_fused_sdpa_mask" in _PATCHED_PATTERN_BUNDLES:
        primitive_names.append("safe_fused_sdpa_mask")
        runtime_primitive_names.append("safe_fused_sdpa_mask")

    return CompileTraceReport(
        arch=arch,
        patch_mode=patch_mode,
        backend_arches=backend_arches,
        verification_state=qualification.verification_state if qualification is not None else "unqualified",
        support_state=decision.support_state,
        blocker_categories=qualification.blocker_categories if qualification is not None else (),
        pattern_traits=report.pattern_traits if report is not None else (),
        matched_bundles=matched_bundle_names,
        installed_bundles=installed_bundles,
        patch_primitives=tuple(dict.fromkeys(primitive_names)),
        runtime_primitives=tuple(dict.fromkeys(runtime_primitive_names)),
        adapters=tuple(dict.fromkeys(adapter_names)),
        qualification_reason=qualification.reason if qualification is not None else "architecture not discovered",
        decision_mode=decision.policy_mode,
        decision_enabled=decision.enabled,
        decision_reason=decision.reason,
        fallback_allowed=decision.fallback_allowed,
        strict_requested=decision.strict_requested,
        backend_qualification_arches=tuple(qual.arch for qual in decision.backend_qualifications),
        recommendations=decision.setting_recommendations,
        direct_protocols=patchability.direct_protocols,
        inferred_protocols=patchability.inferred_protocols,
        satisfied_protocols=patchability.satisfied_protocols,
        missing_protocols=patchability.missing_protocols,
    )


def explain_compile_support(
    model_or_arch,
    *,
    policy: MLXVLMCompilePolicy | None = None,
    args=None,
) -> str:
    """Return a human-readable summary of compile support and patch selection."""

    trace = trace_compile_application(model_or_arch, policy=policy, args=args)
    lines = [
        f"arch={trace.arch}",
        f"patch_mode={trace.patch_mode}",
        f"support_state={trace.support_state}",
        f"verification_state={trace.verification_state}",
        f"decision={trace.decision_mode}:{'enabled' if trace.decision_enabled else 'disabled'}",
        f"decision_reason={trace.decision_reason}",
    ]
    if trace.backend_arches:
        lines.append("backend_arches=" + ",".join(trace.backend_arches))
    if trace.backend_qualification_arches:
        lines.append(
            "backend_qualifications=" + ",".join(trace.backend_qualification_arches)
        )
    if trace.pattern_traits:
        lines.append("traits=" + ",".join(trace.pattern_traits))
    if trace.matched_bundles:
        lines.append("matched_bundles=" + ",".join(trace.matched_bundles))
    if trace.patch_primitives:
        lines.append("patch_primitives=" + ",".join(trace.patch_primitives))
    if trace.runtime_primitives:
        lines.append("runtime_primitives=" + ",".join(trace.runtime_primitives))
    if trace.adapters:
        lines.append("adapters=" + ",".join(trace.adapters))
    if trace.satisfied_protocols:
        lines.append("protocols=" + ",".join(trace.satisfied_protocols))
    if trace.direct_protocols:
        lines.append("direct_protocols=" + ",".join(trace.direct_protocols))
    if trace.inferred_protocols:
        lines.append("inferred_protocols=" + ",".join(trace.inferred_protocols))
    if trace.missing_protocols:
        lines.append("missing_protocols=" + ",".join(trace.missing_protocols))
    if trace.blocker_categories:
        lines.append("blockers=" + ",".join(trace.blocker_categories))
    if trace.recommendations:
        lines.append(
            "recommendations="
            + "; ".join(
                f"{rec.setting}={rec.recommended_value} ({rec.reason})"
                for rec in trace.recommendations
            )
        )
    return "\n".join(lines)


def install_mlx_compile_patches():
    """Install every shared compile patch bundle once and rebuild reports."""

    global _PATCHES_INSTALLED
    if _PATCHES_INSTALLED:
        return build_compile_qualifications()

    _install_safe_fused_sdpa_mask_patches()
    _PATCHED_PATTERN_BUNDLES.add("safe_fused_sdpa_mask")

    for bundle in list_compile_pattern_bundles():
        _apply_compile_patch_plan(_resolve_compile_patch_plan(bundle))
        _PATCHED_PATTERN_BUNDLES.add(bundle.name)

    _install_qwen_video_tensor_patches()
    _PATCHES_INSTALLED = True
    _invalidate_qualification_cache()
    return build_compile_qualifications()


def summarize_compile_qualifications() -> dict[str, int]:
    """Return a small summary snapshot of current compile qualification state."""

    qualifications = build_compile_qualifications().values()
    out = {
        "architectures": 0,
        "training_compile_ready": 0,
        "generation_compile_ready": 0,
        "patched": 0,
        "pattern_candidates": 0,
        "bundles_installed": len(_PATCHED_PATTERN_BUNDLES),
        "supported_verified": 0,
        "supported_inferred": 0,
        "patched_unverified": 0,
        "fallback_only": 0,
        "unsupported": 0,
    }
    for qual in qualifications:
        out["architectures"] += 1
        out["training_compile_ready"] += int(qual.training_compile)
        out["generation_compile_ready"] += int(qual.generation_compile)
        out["patched"] += int(qual.patched)
        out["pattern_candidates"] += int(qual.verification_state == "pattern_candidate")
        out[qual.support_state] += 1
    return out
