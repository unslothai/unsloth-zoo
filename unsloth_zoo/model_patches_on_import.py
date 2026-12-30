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

"""Runs the patches of a transformers model right after its module is imported, so that `import unsloth` need not import
some fifty model families only to patch them. UNSLOTH_LAZY_MODEL_PATCHES=0 patches all of them at start."""

import os
import sys
import threading

__all__ = ["PATCHED_MODULES", "is_waiting", "is_waiting_for", "is_patching", "run_with", "run_model_patches", "patch_before_compile"]

# Patch in TEMPORARY_PATCHES: every transformers.models module it imports or changes; a bare family is its modeling file.
# Not here, so that they run at start: patches that also change something outside their models, and those of Gemma 3 and
# CSM, which have to import their models before patch_transformers_masks changes the mask builders.
PATCHED_MODULES = {
    "patch_modernbert_attention_mask": "modernbert",
    "patch_GraniteMoeHybridMambaLayer_cuda_kernels_forward": "granitemoehybrid",
    "patch_MllamaVisionEncoderLayer": "mllama",
    "patch_Lfm2VlMultiModalProjector": "lfm2_vl",
    "patch_qwen2vl_image_processor_pixel_attrs": "qwen2_5_vl.image_processing_qwen2_5_vl qwen2_vl.image_processing_qwen2_vl",
    "patch_idefics2_image_processor_leading_text_row": "idefics2.image_processing_idefics2 idefics2.image_processing_idefics2_fast idefics2.image_processing_pil_idefics2",
    "patch_deepseek_v2_moe_alias": "deepseek_v2",
    "patch_granitemoe_router_logits_recording": "granitemoe granitemoe_swa granitemoehybrid granitemoeshared",
    "patch_HiggsAudioV2Embeddings_autocast_dtype": "higgs_audio_v2",
    "patch_UMT5_scale_decoder_outputs": "umt5.configuration_umt5 umt5",
    "patch_GraniteMoeHybridDecoderLayer_float16": "granitemoehybrid",
    "patch_GraniteMoeHybridRMSNorm_dtype": "granitemoehybrid",
    "patch_Gemma3nTextAltUp_functions": "gemma3n",
    "patch_Gemma3nModel_get_placeholder_mask": "gemma3n",
    "patch_Gemma3nTextAttention_kv_sharing": "gemma3n",
    "patch_Gemma4Config_kv_shared_zero": "gemma4.configuration_gemma4",
    "patch_Gemma4TextConfig_kv_shared_zero": "gemma4.configuration_gemma4",
    "patch_Gemma4TextModel_forward_kv_shared_no_cache": "gemma4",
    "patch_Gemma4Model_audio_feature_dtype": "gemma4",
    "patch_Gemma4Model_forward_kv_shared_no_cache": "gemma4",
    "patch_Gemma4Unified_forward_kv_shared_no_cache": "gemma4_unified",
    "patch_Gemma4AudioAttention": "gemma4",
    "patch_Gemma4AudioModel_eager_mask": "gemma4",
    "patch_added_token_per_layer_rows": "gemma3n gemma4",
    "patch_Gemma4TextMLP": "gemma4",
    "patch_Gemma4VisionPoolerFP16": "gemma4",
    "patch_Gemma4MultimodalEmbedder_forward": "gemma4",
    "patch_MistralLarge4TextAttention_kv_sharing": "mistral_large4",
    "patch_MistralLarge4TextDecoderLayer_trainable_rope": "mistral_large4",
    "patch_per_layer_input_gradient": "gemma3n gemma4",
    "patch_gpt_oss_bnb4bit_auto": "gpt_oss",
    "patch_qwen3_moe": "qwen3_moe",
    "patch_qwen3_vl_moe": "qwen3_vl_moe.configuration_qwen3_vl_moe qwen3_vl_moe",
    "patch_qwen3_next_moe": "qwen3_next",
    "patch_qwen2_moe": "qwen2_moe",
    "patch_qwen3_5_moe": "qwen3_5_moe",
    "patch_qwen4_exp": "qwen4 qwen4_exp qwen4_moe",
    "patch_gated_norm_fp16": "qwen3_5 qwen3_5_moe qwen4 qwen4_exp qwen4_moe",
    "patch_gated_delta_l2norm": "qwen3_next qwen3_5 qwen3_5_moe qwen4 qwen4_exp qwen4_moe",
    "patch_glm4_moe": "glm4_moe_lite",
    "patch_glm4_moe_standard": "glm4_moe",
    "patch_deepseek_v3": "deepseek_v3",
    "patch_deepseek_v4_rmsnorm_dtype": "deepseek_v4",
    "patch_deepseek_v32_sparse_skip": "deepseek_v32",
    "patch_glm_moe_dsa_sparse_skip": "glm_moe_dsa",
    "patch_minimax_m3_sparse_skip": "minimax_m3_vl",
    "patch_deepseek_v4_sparse_skip": "deepseek_v4",
    "patch_deepseek_v4_sparse_flex": "deepseek_v4",
    "patch_minimax_m3_sparse_flex": "minimax_m3_vl",
    "patch_dsa_sparse_flex": "deepseek_v32 glm_moe_dsa",
    "patch_glm5_kda_safe_gate": "glm5_next",
    "patch_glm5_next_sparse": "glm5_next",
    "patch_gemma4_grpo_hidden_states": "gemma4",
    "patch_gemma4_moe": "gemma4",
    "patch_lfm2_moe": "lfm2_moe",
    "patch_step3p7_moe": "step3p7",
    "patch_mixtral_moe": "mixtral",
    "patch_moe_legacy_router_replay": "qwen3_moe mixtral qwen2_moe qwen3_next olmoe ernie4_5_moe phimoe granitemoe granitemoehybrid granitemoeshared deepseek_v3 glm4_moe gpt_oss",
    "patch_llama4_moe": "llama4",
    "patch_inkling_text_config": "inkling.configuration_inkling",
    "patch_inkling_double_embed_norm": "inkling",
    "patch_inkling2_moe_experts": "inkling2 inkling2_loop",
    "patch_ernie4_5_moe": "ernie4_5_moe ernie4_5_vl_moe",
    "patch_PixtralAttention": "pixtral",
    "patch_MinistralAttention": "ministral",
    "patch_MinistralModel_forward": "ministral",
    "patch_NemotronAsrStreamingEncoder_eager_mask": "nemotron_asr_streaming",
    "patch_vl_video_rope_index": "ernie4_5_vl_moe qwen2_5_vl qwen2_vl",
}


def _full_name(module):
    family, inside, _ = module.partition(".")
    return f"transformers.models.{module}" if inside else f"transformers.models.{family}.modeling_{family}"


PATCHED_MODULES = {patch: tuple(map(_full_name, modules.split())) for patch, modules in PATCHED_MODULES.items()}
WATCHED = frozenset(module for modules in PATCHED_MODULES.values() for module in modules)

_run = None
_running = threading.local()
_patched_at_import = set()


def run_with(run):
    """run(patch) applies one patch when its model is imported. Until this is called, no patch waits."""
    global _run
    from .fused_losses.forward_install import _ModelingFinder

    if os.environ.get("UNSLOTH_LAZY_MODEL_PATCHES", "1") != "0" and any(
        isinstance(finder, _ModelingFinder) for finder in sys.meta_path
    ):
        _run = run


def is_waiting(patch):
    modules = PATCHED_MODULES.get(getattr(patch, "__name__", None))
    return _run is not None and modules is not None and not any(module in sys.modules for module in modules)


def is_waiting_for(module):
    """True if the import of `module` will run its patches, so a patch of many models need not import it."""
    return _run is not None and module in WATCHED and module not in sys.modules


def is_patching():
    return getattr(_running, "importing", False)


def run_model_patches(name):
    if _run is None or name not in WATCHED:
        return
    _patched_at_import.add(name)
    _run_patches(name, importing=True)


def patch_before_compile(name):
    """Patch a model again before its source is read: at its import the patches could not ask the GPU for a backend."""
    if name in _patched_at_import:
        _patched_at_import.discard(name)
        _run_patches(name, importing=False)


def _run_patches(name, importing):
    import torch
    from .temporary_patches.common import TEMPORARY_PATCHES

    active = _running.__dict__.setdefault("patches", set())
    before, _running.importing = is_patching(), importing
    try:
        # A model may be imported while torch.device("meta") is on; some patches try their model's code on small tensors.
        with torch.device("cpu"):
            for patch in TEMPORARY_PATCHES:
                patch_name = getattr(patch, "__name__", None)
                # A patch of several models imports the others itself and patches each once its import returns.
                if name not in PATCHED_MODULES.get(patch_name, ()) or patch_name in active:
                    continue
                active.add(patch_name)
                try:
                    _run(patch)
                finally:
                    active.discard(patch_name)
    finally:
        _running.importing = before
