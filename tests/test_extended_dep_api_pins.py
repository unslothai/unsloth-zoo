# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Upstream drift is never skipped when zoo uses the symbol unconditionally."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from typing import Iterable

import pytest


# Helpers are intentional copies of test_zoo_source_upstream_refs.py, keeping this file self-contained.


def _resolve(dotted: str) -> object:
    parts = dotted.split(".")
    obj: object = None
    consumed: list[str] = []
    for i in range(len(parts), 0, -1):
        mod_name = ".".join(parts[:i])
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
            raise AssertionError(
                f"DRIFT DETECTED: `{mod_name}` exists but its imports "
                f"fail on this install ({type(exc).__name__}: {exc})."
            )
    if obj is None:
        raise AssertionError(
            f"DRIFT DETECTED: could not locate any module prefix of "
            f"`{dotted}`; zoo references this dotted path unconditionally."
        )
    for attr in parts[len(consumed):]:
        if not hasattr(obj, attr):
            walked = ".".join(consumed + [attr])
            raise AssertionError(
                f"DRIFT DETECTED: `{walked}` missing on installed upstream "
                f"(walked from `{dotted}`); zoo callsite cited in test "
                "docstring will ImportError/AttributeError at runtime."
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
    assert not missing, "DRIFT DETECTED: missing upstream symbols:\n" + "\n".join(missing)


def _require_module(name: str):
    return pytest.importorskip(name)



def test_accelerate_init_empty_weights_signature_shape():
    _require_module("accelerate")
    fn = _resolve("accelerate.init_empty_weights")
    sig = inspect.signature(fn)
    required = [
        p for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if required:
        pytest.fail(
            "DRIFT DETECTED: accelerate.init_empty_weights now requires "
            f"positional args {required}; both zoo callsites use it as "
            "a zero-arg context manager (empty_model.py:238, 322) and "
            "will TypeError on the meta-model construction path."
        )


def test_accelerate_init_empty_weights_is_context_manager():
    _require_module("accelerate")
    accelerate = importlib.import_module("accelerate")
    cm = accelerate.init_empty_weights()
    if not (hasattr(cm, "__enter__") and hasattr(cm, "__exit__")):
        pytest.fail(
            "DRIFT DETECTED: accelerate.init_empty_weights() no longer "
            "returns a context manager; empty_model.py:238/322 "
            "`with init_empty_weights():` will TypeError at runtime."
        )
    cm.__enter__()
    cm.__exit__(None, None, None)


def test_accelerate_utils_imports_module_surface():
    _require_module("accelerate")
    _resolve_all([
        "accelerate.utils",
        "accelerate.utils.imports",
    ])



def test_safetensors_safe_open_top_level_exists():
    _resolve("safetensors.safe_open")


def test_safetensors_safe_open_signature_shape():
    _require_module("safetensors")
    safe_open = _resolve("safetensors.safe_open")
    # safe_open is a Rust-backed class, so inspect.signature may fail.
    try:
        sig = inspect.signature(safe_open)
    except (TypeError, ValueError):
        if not hasattr(safe_open, "__init__"):
            pytest.fail(
                "DRIFT DETECTED: safetensors.safe_open has no inspectable "
                "signature AND no __init__; saving_utils.py:153 cannot "
                "validate its 2-positional + device-kwarg call shape."
            )
        return
    params = list(sig.parameters)
    if not params or params[0] not in ("filename", "path"):
        pytest.fail(
            f"DRIFT DETECTED: safetensors.safe_open first parameter is "
            f"{params[:1]!r}; saving_utils.py:153 expects filename-first."
        )


def test_safetensors_torch_save_file_top_level():
    _resolve("safetensors.torch.save_file")


def test_safetensors_torch_save_file_signature():
    _require_module("safetensors")
    save_file = _resolve("safetensors.torch.save_file")
    sig = inspect.signature(save_file)
    expected = {"tensors", "filename", "metadata"}
    missing = expected - set(sig.parameters)
    if missing:
        pytest.fail(
            f"DRIFT DETECTED: safetensors.torch.save_file lost parameters "
            f"{sorted(missing)}; saving_utils.py:154 + sharded-write "
            "callsites will TypeError at runtime."
        )


def test_safetensors_torch_types_mapping_present():
    """A fallback dtype table would silently mis-type BF16/FP8 weights in sharded saves."""
    _require_module("safetensors")
    st_torch = importlib.import_module("safetensors.torch")
    if not hasattr(st_torch, "_TYPES"):
        pytest.fail(
            "DRIFT DETECTED: safetensors.torch._TYPES private mapping is "
            "gone; saving_utils.py:512 falls back to a hardcoded dtype "
            "table that silently mis-types BF16/FP8 weights in sharded "
            "save."
        )
    types_map = st_torch._TYPES
    string_keys = {str(k).lower() for k in types_map.keys()}
    for needed in ("bf16", "f16", "f32"):
        if not any(needed in k for k in string_keys):
            pytest.fail(
                f"DRIFT DETECTED: safetensors.torch._TYPES dropped {needed} "
                "coverage; sharded save dtype probe will miss tensors."
            )


def test_safetensors_torch_load_file_present():
    _require_module("safetensors")
    _resolve("safetensors.torch.load_file")



def test_bnb_top_level_import_and_version_attr():
    bnb = _require_module("bitsandbytes")
    if not hasattr(bnb, "__version__"):
        pytest.fail(
            "DRIFT DETECTED: bitsandbytes.__version__ missing; device_type.py:"
            "260 (HIP gate) and patching_utils.py:40 (0.46 gate) "
            "AttributeError at zoo import."
        )


def test_bnb_nn_linear4bit_top_level():
    _require_module("bitsandbytes")
    _resolve_all([
        "bitsandbytes.nn.Linear4bit",
        "bitsandbytes.nn.modules.Linear4bit",
    ])


def test_bnb_linear4bit_constructor_kwargs_preserved():
    _require_module("bitsandbytes")
    Linear4bit = _resolve("bitsandbytes.nn.Linear4bit")
    sig = inspect.signature(Linear4bit.__init__)
    if "compute_dtype" not in sig.parameters:
        pytest.fail(
            "DRIFT DETECTED: bitsandbytes.nn.Linear4bit.__init__ lost "
            "`compute_dtype` kwarg; vllm_utils.py:484 + temporary_patches "
            "compute-dtype override break silently."
        )


def test_bnb_nn_modules_params4bit_present():
    _require_module("bitsandbytes")
    _resolve("bitsandbytes.nn.modules.Params4bit")


def test_bnb_fix_4bit_weight_quant_state_from_module_present():
    _require_module("bitsandbytes")
    _resolve(
        "bitsandbytes.nn.modules.fix_4bit_weight_quant_state_from_module",
    )


def test_bnb_matmul_4bit_top_level_and_signature():
    _require_module("bitsandbytes")
    matmul_4bit = _resolve("bitsandbytes.matmul_4bit")
    sig = inspect.signature(matmul_4bit)
    expected = {"A", "B", "quant_state", "bias"}
    missing = expected - set(sig.parameters)
    if missing:
        pytest.fail(
            f"DRIFT DETECTED: bitsandbytes.matmul_4bit lost parameters "
            f"{sorted(missing)}; the patched Linear4bit.forward in "
            "temporary_patches/bitsandbytes.py:106 cannot bind its "
            "positional args."
        )


def test_bnb_functional_dequantize_4bit_present():
    _require_module("bitsandbytes")
    _resolve("bitsandbytes.functional.dequantize_4bit")


def test_bnb_functional_quantstate_present_and_from_dict():
    _require_module("bitsandbytes")
    QuantState = _resolve("bitsandbytes.functional.QuantState")
    if not hasattr(QuantState, "from_dict"):
        pytest.fail(
            "DRIFT DETECTED: bitsandbytes.functional.QuantState.from_dict "
            "removed; vllm_utils.py:495 monkey-rebind has nothing to "
            "shadow."
        )


def test_bnb_utils_pack_unpack_tensor_dict_present():
    _require_module("bitsandbytes")
    _resolve_all([
        "bitsandbytes.utils.pack_dict_to_tensor",
        "bitsandbytes.utils.unpack_tensor_to_dict",
    ])


def test_bnb_functional_module_exists():
    """bitsandbytes 0.50-dev moved functional to bnb._functional; zoo needs the old name."""
    _require_module("bitsandbytes")
    _resolve("bitsandbytes.functional")


def test_bnb_nn_modules_module_path_present():
    _require_module("bitsandbytes")
    _resolve("bitsandbytes.nn.modules")



def test_triton_top_level_version_attr():
    triton_mod = _require_module("triton")
    if not hasattr(triton_mod, "__version__"):
        pytest.fail(
            "DRIFT DETECTED: triton.__version__ missing; compiler.py:95 "
            "version gate AttributeError at zoo import."
        )


def test_triton_runtime_autotuner_class_present():
    _require_module("triton")
    _resolve("triton.runtime.autotuner.Autotuner")


def test_triton_set_allocator_top_level_present():
    triton_mod = _require_module("triton")
    if not hasattr(triton_mod, "set_allocator"):
        pytest.fail(
            "DRIFT DETECTED: triton.set_allocator removed/renamed; "
            "temporary_patches/moe_utils.py:217 AttributeError when MoE "
            "merge-allocator hook fires."
        )


def test_triton_set_allocator_signature_accepts_one_arg():
    triton_mod = _require_module("triton")
    set_alloc = triton_mod.set_allocator
    sig = inspect.signature(set_alloc)
    required = [
        p for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if len(required) != 1:
        pytest.fail(
            f"DRIFT DETECTED: triton.set_allocator now requires "
            f"{len(required)} positional args (was 1); "
            "temporary_patches/moe_utils.py:217 single-arg call breaks."
        )


def test_triton_language_namespace_present():
    _require_module("triton")
    _resolve("triton.language")


def test_triton_jit_decorator_present():
    triton_mod = _require_module("triton")
    if not callable(getattr(triton_mod, "jit", None)):
        pytest.fail(
            "DRIFT DETECTED: triton.jit removed/renamed; every Unsloth "
            "Triton kernel in unsloth_compiled_cache/* fails to compile."
        )



def test_datasets_load_dataset_top_level():
    _require_module("datasets")
    _resolve("datasets.load_dataset")


def test_datasets_iterable_dataset_classmethod_for_isinstance():
    datasets = _require_module("datasets")
    ID = getattr(datasets, "IterableDataset", None)
    if ID is None:
        pytest.fail(
            "DRIFT DETECTED: datasets.IterableDataset missing on top "
            "level; tokenizer_utils.py:294, training_utils.py:50 "
            "isinstance returns False -> streaming-mode SFT path dropped."
        )
    if not isinstance(ID, type):
        pytest.fail(
            f"DRIFT DETECTED: datasets.IterableDataset is now "
            f"{type(ID).__name__}, not a class; isinstance() callsites "
            "raise TypeError."
        )


def test_datasets_dataset_dict_top_level():
    _require_module("datasets")
    _resolve("datasets.DatasetDict")


def test_datasets_torchcodec_audio_decoder_present_or_absent_cleanly():
    """A missing torchcodec is not drift."""
    _require_module("datasets")
    spec = importlib.util.find_spec("datasets.features._torchcodec")
    if spec is None:
        return
    try:
        mod = importlib.import_module("datasets.features._torchcodec")
    except ModuleNotFoundError as exc:
        if "torchcodec" in str(exc):
            pytest.skip(
                f"`datasets.features._torchcodec` requires the optional "
                f"`torchcodec` package which isn't installed on this CI "
                f"runner ({exc}); zoo's call site is try/except wrapped."
            )
        pytest.fail(
            "DRIFT DETECTED: datasets.features._torchcodec exists but "
            f"fails to import ({exc!r}); dataset_utils.py:873 "
            "AudioDecoder patch silently no-ops on audio datasets."
        )
    except Exception as exc:
        pytest.fail(
            "DRIFT DETECTED: datasets.features._torchcodec exists but "
            f"fails to import ({exc!r}); dataset_utils.py:873 "
            "AudioDecoder patch silently no-ops on audio datasets."
        )
    if not hasattr(mod, "AudioDecoder"):
        pytest.fail(
            "DRIFT DETECTED: datasets.features._torchcodec lost "
            "AudioDecoder class; dataset_utils.py:873 patch site has no "
            "type to patch and audio datasets return raw decoders."
        )



def test_hf_hub_top_level_save_path_symbols():
    _require_module("huggingface_hub")
    _resolve_all([
        "huggingface_hub.snapshot_download",
        "huggingface_hub.hf_hub_download",
        "huggingface_hub.HfFileSystem",
    ])


def test_hf_hub_hfapi_and_modelcard_top_level():
    _require_module("huggingface_hub")
    _resolve_all([
        "huggingface_hub.HfApi",
        "huggingface_hub.ModelCard",
    ])


def test_hf_hub_hfapi_method_surface():
    _require_module("huggingface_hub")
    HfApi = _resolve("huggingface_hub.HfApi")
    expected = [
        "create_repo", "upload_file", "upload_folder",
        "create_commit", "file_exists", "snapshot_download",
        "list_repo_files",
    ]
    missing = [m for m in expected if not hasattr(HfApi, m)]
    if missing:
        pytest.fail(
            f"DRIFT DETECTED: huggingface_hub.HfApi lost methods "
            f"{missing}; saving_utils.py + mlx_utils.py upload/commit "
            "paths fail with AttributeError on call."
        )


def test_hf_hub_get_token_top_level_or_utils_fallback():
    _require_module("huggingface_hub")
    found = False
    for path in (
        "huggingface_hub.get_token",
        "huggingface_hub.utils.get_token",
        "huggingface_hub.utils._token.get_token",
    ):
        try:
            _resolve(path)
            found = True
            break
        except AssertionError:
            continue
    if not found:
        pytest.fail(
            "DRIFT DETECTED: none of the three get_token cascade paths "
            "resolve; saving_utils.py:67-73 has no fallback left and "
            "uploads fail to authenticate."
        )


def test_hf_hub_split_state_dict_into_shards_factory_present_and_callable():
    _require_module("huggingface_hub")
    fn = _resolve("huggingface_hub.split_state_dict_into_shards_factory")
    if not callable(fn):
        pytest.fail(
            "DRIFT DETECTED: huggingface_hub."
            "split_state_dict_into_shards_factory is no longer callable; "
            "saving_utils.py:1602 sharded-save factory builder breaks."
        )


def test_hf_hub_get_torch_storage_size_and_id_present():
    _require_module("huggingface_hub")
    _resolve_all([
        "huggingface_hub.get_torch_storage_size",
        "huggingface_hub.get_torch_storage_id",
    ])


def test_hf_hub_serialization_base_parse_size_to_int():
    _require_module("huggingface_hub")
    _resolve("huggingface_hub.serialization._base.parse_size_to_int")


def test_hf_hub_errors_local_entry_not_found_error():
    _require_module("huggingface_hub")
    _resolve("huggingface_hub.errors.LocalEntryNotFoundError")


def test_hf_hub_constants_module_path():
    """Also pinned in test_upstream_import_fixes_drift.py, so a typo in either is still caught."""
    _require_module("huggingface_hub")
    _resolve("huggingface_hub.constants.HF_HUB_OFFLINE")


def test_hf_hub_modelcard_load_method():
    _require_module("huggingface_hub")
    ModelCard = _resolve("huggingface_hub.ModelCard")
    if not hasattr(ModelCard, "load"):
        pytest.fail(
            "DRIFT DETECTED: huggingface_hub.ModelCard.load classmethod "
            "removed; mlx_utils.py:3195 cannot rebuild the source model "
            "card for MLX-derived repos."
        )


def test_hf_hub_snapshot_download_signature_local_dir():
    _require_module("huggingface_hub")
    fn = _resolve("huggingface_hub.snapshot_download")
    sig = inspect.signature(fn)
    if "local_dir" not in sig.parameters:
        pytest.fail(
            "DRIFT DETECTED: huggingface_hub.snapshot_download lost "
            "`local_dir` kwarg; saving_utils.py + mlx_utils.py offline "
            "download flows break."
        )


def test_hf_hub_hf_hub_download_signature_local_dir_and_repo_id():
    _require_module("huggingface_hub")
    fn = _resolve("huggingface_hub.hf_hub_download")
    sig = inspect.signature(fn)
    expected = {"repo_id", "filename", "local_dir"}
    missing = expected - set(sig.parameters)
    if missing:
        pytest.fail(
            f"DRIFT DETECTED: huggingface_hub.hf_hub_download lost "
            f"parameters {sorted(missing)}; saving_utils.py:3088 "
            "TypeError at runtime."
        )


# transformers probes xformers.ops, so a layout change silently disables memory-efficient attention.


def test_xformers_ops_module_present_when_installed():
    if importlib.util.find_spec("xformers") is None:
        pytest.skip("xformers not installed -- nothing to drift-check.")
    try:
        ops = importlib.import_module("xformers.ops")
    except Exception as exc:
        pytest.fail(
            f"DRIFT DETECTED: xformers installed but xformers.ops fails "
            f"to import ({exc!r}); attention kernel dispatch falls back "
            "to eager silently."
        )
    if not hasattr(ops, "memory_efficient_attention"):
        pytest.fail(
            "DRIFT DETECTED: xformers.ops.memory_efficient_attention "
            "removed/renamed; transformers attention selection drops "
            "the xformers backend silently."
        )


def test_xformers_components_module_present_when_installed():
    if importlib.util.find_spec("xformers") is None:
        pytest.skip("xformers not installed -- nothing to drift-check.")
    spec = importlib.util.find_spec("xformers.components")
    if spec is None:
        # Some xformers builds (CPU-only) ship without .components.
        return
    try:
        importlib.import_module("xformers.components")
    except Exception as exc:
        pytest.fail(
            "DRIFT DETECTED: xformers.components import-fails on this "
            f"install ({exc!r}); transformers attention block factory "
            "probes will mis-detect xformers availability."
        )
