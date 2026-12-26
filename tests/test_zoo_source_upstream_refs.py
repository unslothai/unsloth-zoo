# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team.

from __future__ import annotations

import importlib
import importlib.util
from typing import Iterable

import pytest



def _resolve(dotted: str) -> object:
    """Any failure (missing module, import error, missing attribute) reports DRIFT, never SKIP."""
    parts = dotted.split(".")
    obj: object = None
    consumed: list[str] = []
    last_import_error: Exception | None = None
    for i in range(len(parts), 0, -1):
        mod_name = ".".join(parts[:i])
        # Probe metadata first; this NEVER executes module code.
        try:
            spec = importlib.util.find_spec(mod_name)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            continue
        try:
            obj = importlib.import_module(mod_name)
            consumed = parts[:i]
            break
        except ImportError as exc:
            last_import_error = exc
            raise AssertionError(
                f"DRIFT DETECTED: `{mod_name}` exists but its imports "
                f"fail on this install ({type(exc).__name__}: {exc}). "
                "zoo references this dotted path -- a transitively-"
                "missing dep here is exactly the regression class this "
                "suite catches. Either install the dep in CI or remove "
                "the zoo reference."
            )
    if obj is None:
        raise AssertionError(
            f"DRIFT DETECTED: could not locate any module prefix of "
            f"`{dotted}`; zoo references this dotted path -- regression "
            "at the import line (see source comment above the test)."
            + (f" Last ImportError: {last_import_error!r}"
               if last_import_error is not None else "")
        )
    for attr in parts[len(consumed):]:
        if not hasattr(obj, attr):
            walked = ".".join(consumed + [attr])
            raise AssertionError(
                f"DRIFT DETECTED: `{walked}` missing on installed "
                f"upstream (walked from `{dotted}`); zoo references "
                "this exact path -- a rename or removal silently "
                "breaks the zoo patch site cited in the test comment."
            )
        obj = getattr(obj, attr)
        consumed.append(attr)
    return obj


def _resolve_all(dotted_paths: Iterable[str]) -> None:
    missing: list[str] = []
    for d in dotted_paths:
        try:
            _resolve(d)
        except AssertionError as e:
            missing.append(f"  - {d}\n      ({e})")
    assert not missing, "Missing upstream symbols:\n" + "\n".join(missing)


def _skip_if_missing(module_name: str) -> None:
    pytest.importorskip(module_name)


def test_compiler_modeling_flash_attention_utils_top_level():
    _resolve_all([
        "transformers.modeling_flash_attention_utils",
        "transformers.modeling_flash_attention_utils.is_flash_attn_available",
    ])


def test_compiler_masking_utils():
    _resolve("transformers.masking_utils")


def test_compiler_transformers_logging():
    _resolve("transformers.logging")


def test_compiler_generation_mixin():
    _resolve("transformers.generation.GenerationMixin")


def test_compiler_trainer_module_and_class():
    _resolve_all([
        "transformers.trainer",
        "transformers.trainer.Trainer",
    ])


def test_loss_utils_training_args_parallel_mode():
    _resolve_all([
        "transformers.training_args",
        "transformers.training_args.ParallelMode",
    ])


def test_loss_utils_modeling_utils():
    _resolve("transformers.modeling_utils")


def test_loss_utils_loss_module():
    _resolve("transformers.loss.loss_utils")


def test_training_utils_top_level_transformers_surface():
    _resolve_all([
        "transformers.set_seed",
        "transformers.get_scheduler",
        "transformers.Trainer",
        "transformers.trainer_utils.seed_worker",
    ])


def test_training_utils_data_collator_for_lm():
    _resolve("transformers.DataCollatorForLanguageModeling")


def test_training_utils_peft_modules_to_save_wrapper():
    _resolve("peft.utils.ModulesToSaveWrapper")


def test_dataset_utils_datasets_top_level():
    _resolve_all(["datasets.Dataset", "datasets.IterableDataset"])


def test_dataset_utils_data_collator_for_seq2seq():
    _resolve("transformers.DataCollatorForSeq2Seq")


def test_saving_utils_pushtohubmixin():
    _resolve("transformers.modeling_utils.PushToHubMixin")


def test_saving_utils_peft_top_level():
    _resolve_all([
        "peft.PeftModelForCausalLM",
        "peft.PeftModel",
        "peft.utils.integrations.dequantize_module_weight",
    ])


def test_saving_utils_autoconfig():
    _resolve("transformers.AutoConfig")


def test_patching_utils_pretrainedconfig_either_name():
    found = False
    for name in ("PreTrainedConfig", "PretrainedConfig"):
        try:
            _resolve(f"transformers.configuration_utils.{name}")
            found = True
            break
        except AssertionError:
            continue
    assert found, (
        "Neither PreTrainedConfig nor PretrainedConfig exists on "
        "transformers.configuration_utils; unsloth_zoo/patching_utils.py "
        ":247-251 try/except chain has no fallback left."
    )


def test_patching_utils_peft_linear4bit():
    _resolve("peft.tuners.lora.Linear4bit")


def test_patching_utils_integrations_bitsandbytes_module():
    _resolve("transformers.integrations.bitsandbytes")


def test_patching_utils_quantizers_utils_module():
    _resolve("transformers.quantizers.quantizers_utils")



def test_hf_utils_pretrainedconfig_either_name():
    found = False
    for name in ("PreTrainedConfig", "PretrainedConfig"):
        try:
            _resolve(f"transformers.{name}")
            found = True
            break
        except AssertionError:
            continue
    assert found, (
        "Neither PreTrainedConfig nor PretrainedConfig present on "
        "`transformers`; unsloth_zoo/hf_utils.py:25-28 has no name to "
        "bind to and dtype_from_config() breaks."
    )


def test_hf_utils_auto_processor_and_tokenizer():
    _resolve_all([
        "transformers.AutoTokenizer",
        "transformers.AutoProcessor",
    ])


def test_hf_utils_processor_mapping_names():
    _resolve(
        "transformers.models.auto.processing_auto.PROCESSOR_MAPPING_NAMES",
    )


def test_hf_utils_peft_config_top_level():
    _resolve("peft.PeftConfig")



def test_utils_auto_quantization_config():
    _resolve("transformers.quantizers.AutoQuantizationConfig")



def test_empty_model_accelerate_init_empty_weights():
    _resolve("accelerate.init_empty_weights")


def test_empty_model_siglip_vision_model():
    _resolve("transformers.models.siglip.modeling_siglip.SiglipVisionModel")


def test_empty_model_auto_model_for_causal_lm():
    _resolve("transformers.AutoModelForCausalLM")



def test_top_level_datasets_module():
    _resolve("datasets")



def test_peft_utils_peft_tuners_lora_module():
    _resolve("peft.tuners.lora")



def test_temporary_patches_utils_kwargs_typing():
    found_any = False
    for path in (
        "transformers.processing_utils.Unpack",
        "transformers.utils.TransformersKwargs",
        "transformers.modeling_flash_attention_utils.FlashAttentionKwargs",
        "transformers.utils.LossKwargs",
    ):
        try:
            _resolve(path)
            found_any = True
        except AssertionError:
            continue
    assert found_any, (
        "None of Unpack / TransformersKwargs / FlashAttentionKwargs / "
        "LossKwargs resolved; zoo temporary_patches/utils.py KWARGS_TYPE "
        "cascade exhausts and zoo import-time NameErrors."
    )


def test_temporary_patches_utils_transformers_version():
    _resolve("transformers.__version__")



def test_temp_patches_misc_loss_for_causal_lm_loss():
    """CSM patches monkey-rebind ForCausalLMLoss; a rename silently disables them."""
    _resolve("transformers.loss.loss_utils.ForCausalLMLoss")


def test_temp_patches_misc_modeling_layers_grad_ckpt():
    _resolve(
        "transformers.modeling_layers.GradientCheckpointingLayer",
    )


def test_temp_patches_misc_all_attention_functions():
    _resolve("transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS")


def test_temp_patches_misc_import_utils():
    _resolve("transformers.utils.import_utils")


def test_temp_patches_misc_peft_lora_bnb():
    _resolve("peft.tuners.lora.bnb")


def test_temp_patches_misc_models_auto_modeling_auto():
    _resolve("transformers.models.auto.modeling_auto")


def test_temp_patches_misc_pretrained_tokenizer_base_top_level():
    _resolve("transformers.PreTrainedTokenizerBase")



def test_temp_patches_gemma_processing_surface():
    """Gemma3ProcessorKwargs is left out: it is gone in 5.29 and the patch falls back to ProcessingKwargs."""
    _resolve_all([
        "transformers.models.gemma3.processing_gemma3.Gemma3Processor",
        "transformers.processing_utils.ProcessingKwargs",
        "transformers.image_utils.make_nested_list_of_images",
        "transformers.feature_extraction_utils.BatchFeature",
        "transformers.utils.to_py_obj",
    ])



def test_temp_patches_gemma4_cache_utils():
    _resolve_all([
        "transformers.cache_utils.DynamicCache",
        "transformers.cache_utils.StaticCache",
    ])



def test_temp_patches_moe_utils_param_wrapper():
    _resolve("peft.tuners.lora.layer.ParamWrapper")



def test_logging_utils_utils_notebook():
    _resolve("transformers.utils.notebook")


def test_logging_utils_trainer_progress_callback():
    _resolve_all([
        "transformers.trainer.is_in_notebook",
        "transformers.trainer.DEFAULT_PROGRESS_CALLBACK",
    ])


def test_logging_utils_trl_trainer_module():
    _skip_if_missing("trl")
    _resolve("trl.trainer")



def test_temp_patches_pixtral_rotary_emb():
    _resolve(
        "transformers.models.pixtral.modeling_pixtral.apply_rotary_pos_emb",
    )



def test_vllm_lora_worker_manager_top_level():
    _skip_if_missing("vllm")
    _resolve_all([
        "vllm.config.LoRAConfig",
        "vllm.logger.init_logger",
        "vllm.lora.peft_helper.PEFTHelper",
        "vllm.lora.request.LoRARequest",
        "vllm.lora.utils.get_adapter_absolute_path",
    ])


def test_vllm_lora_worker_manager_vllm_config_top_level():
    _skip_if_missing("vllm")
    _resolve("vllm.config.VllmConfig")



def test_vllm_utils_top_level_peft_type():
    _resolve("peft.PeftType")


def test_vllm_utils_sampling_params_path():
    _skip_if_missing("vllm")
    _resolve("vllm.SamplingParams")


def test_vllm_utils_models_registry():
    _skip_if_missing("vllm")
    _resolve("vllm.model_executor.models.registry.ModelRegistry")



def test_temp_patches_mxfp4_module_path():
    _resolve("transformers.integrations.mxfp4")


def test_temp_patches_mxfp4_tensor_parallel_helper():
    _resolve(
        "transformers.integrations.tensor_parallel.shard_and_distribute_module",
    )



def test_qwen2_vl_image_processor_class():
    pytest.importorskip("torchvision")  # transformers qwen2_vl imports it
    _resolve(
        "transformers.models.qwen2_vl.image_processing_qwen2_vl.Qwen2VLImageProcessor",
    )


def test_qwen2_5_vl_image_processor_class_gated_on_v5():
    """On 5.x Qwen2.5-VL reuses Qwen2VLImageProcessor, so zoo's try/except import no-ops."""
    import transformers
    from packaging.version import Version
    if Version(transformers.__version__) < Version("5.0.0"):
        pytest.skip(
            "qwen2_5_vl.image_processing_qwen2_5_vl not required on "
            f"transformers {transformers.__version__} (zoo patch is "
            "version-gated to >= 5.0.0)"
        )
    if Version(transformers.__version__) >= Version("5.0.0"):
        pytest.skip(
            f"transformers {transformers.__version__}: slow image "
            "processors removed, Qwen2.5-VL now reuses "
            "Qwen2VLImageProcessor at runtime; zoo's misc.py:1500-1506 "
            "patch site is try/except'd and silently no-ops (covered "
            "by the Qwen2VLImageProcessor patch at misc.py:1485-1498)"
        )
    pytest.importorskip("torchvision")  # transformers qwen2_5_vl imports it
    _resolve(
        "transformers.models.qwen2_5_vl.image_processing_qwen2_5_vl.Qwen2_5_VLImageProcessor",
    )
