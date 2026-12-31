# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""vLLM on Apple Silicon through the vllm-metal platform plugin."""

import atexit
import contextlib
import importlib.util
import itertools
import os
import shutil
import tempfile
import warnings
import weakref

from .peft_interop import (
    MLX_WEIGHTS_FILE, PEFT_WEIGHTS_FILE, convert_mlx_dir_to_peft, convert_peft_dir_to_mlx, detect_adapter_format,
)

__all__ = [
    "VLLM_ENV",
    "vllm_metal_available",
    "use_vllm",
    "load_vllm",
    "attach_vllm_engine",
    "save_lora",
    "load_lora",
    "release_lora",
]

VLLM_ENV = "UNSLOTH_MLX_VLLM"
_INSTALL_HINT = (
    "vLLM runs on Apple Silicon through vllm-metal, which ships for Python 3.12 only: "
    "https://github.com/vllm-project/vllm-metal"
)
_LORA_IDS = itertools.count(1)
_scratch_root = None
# Maps an in-memory request path to the engine holding its live adapter; no file exists there.
_IN_MEMORY_LORAS = weakref.WeakValueDictionary()
_IN_MEMORY_ROOT = "/unsloth-in-memory-lora/"
_IN_MEMORY_PATHS = (f"{_IN_MEMORY_ROOT}{n}" for n in itertools.count(1))


def _installed():
    return importlib.util.find_spec("vllm") is not None and importlib.util.find_spec("vllm_metal") is not None


def _metal_platform_error():
    """None when vLLM imports and resolves vllm-metal's Metal platform, otherwise why it does not."""
    if not _installed():
        return "vLLM and vllm-metal are not installed"
    try:
        # LLM is a lazy attribute with imports of its own, so load it here too.
        from vllm import LLM  # noqa: F401
        from vllm.platforms import current_platform
    except Exception as error:
        return f"vLLM failed to import ({type(error).__name__}: {error})"
    # Also covers VLLM_PLUGINS leaving out the metal plugin.
    platform = type(current_platform)
    if not platform.__module__.startswith("vllm_metal."):
        return f"vLLM resolved the {platform.__name__} platform, not vllm-metal's Metal platform"
    return None


def vllm_metal_available():
    return _metal_platform_error() is None


def use_vllm(fast_inference):
    choice = os.environ.get(VLLM_ENV, "").strip()
    if choice not in ("", "0", "1"):
        raise ValueError(f"Unsloth MLX: {VLLM_ENV}={choice!r}; expected 0 (MLX generation) or 1 (vLLM).")
    if not fast_inference or choice == "0":
        return False
    error = _metal_platform_error()
    if error is None:
        return True
    if choice == "1":
        raise ImportError(f"Unsloth MLX: {VLLM_ENV}=1 needs vLLM, but {error}. {_INSTALL_HINT}")
    if _installed():
        warnings.warn(f"Unsloth MLX: fast_inference keeps MLX generation because {error}.", stacklevel=2)
    return False


def _training_dtype(model):
    import collections

    import mlx.core as mx
    from mlx.utils import tree_flatten

    counts = collections.Counter(a.dtype for _, a in tree_flatten(model.parameters()) if mx.issubdtype(a.dtype, mx.floating))
    return counts.most_common(1)[0][0] if counts else None


def _bare_path(model):
    """Maps a LoRA wrapper's base layer path (``q_proj.linear``) to the bare model's (``q_proj``)."""
    from .utils import iter_mlx_lora_modules

    bases = {}
    for name, module in iter_mlx_lora_modules(model):
        for child in ("linear", "embedding"):
            if hasattr(module, child):
                bases[f"{name}.{child}" if name else child] = name
                break

    def bare(path):
        parts = path.split(".")
        for end in range(len(parts), 0, -1):
            prefix = ".".join(parts[:end])
            if prefix in bases:
                return ".".join(filter(None, (bases[prefix], *parts[end:])))
        return path

    return bare


def _quantize_like(engine_model, model):
    """Quantize engine layers as the training model's: same group size, bits and mode."""
    import mlx.nn as nn

    bare = _bare_path(model)
    quantized = {bare(path): m for path, m in model.named_modules() if hasattr(m, "scales") and hasattr(m, "bits")}
    if quantized:
        nn.quantize(engine_model, class_predicate=lambda path, module: (
            path in quantized and hasattr(module, "to_quantized")
            and dict(group_size=quantized[path].group_size, bits=quantized[path].bits, mode=getattr(quantized[path], "mode", "affine"))))
    return engine_model


def _counterpart(engine_model, model):
    """Model, or its language_model when mlx-lm names weights without ``language_model.``."""
    paths = {path for path, _ in engine_model.named_modules()}
    for part in (model, getattr(model, "language_model", None)):
        if part is not None and paths <= {path for path, _ in part.named_modules()}:
            return part
    return model


def _share_weights(engine_model, model):
    """Share model's arrays with the engine when every name and shape matches; float precision may differ."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    wanted = dict(tree_flatten(engine_model.parameters()))
    bare = _bare_path(model)
    trained = {bare(name): array for name, array in tree_flatten(model.parameters())}
    floating = lambda a: mx.issubdtype(a.dtype, mx.floating)
    # Integer dtypes must match: packed weights of another quantization mode can share a shape.
    if any(name not in trained or trained[name].shape != array.shape
           or (trained[name].dtype != array.dtype and not (floating(array) and floating(trained[name])))
           for name, array in wanted.items()):
        return False
    engine_model.update(tree_unflatten([(name, trained[name]) for name in wanted]))
    return True


@contextlib.contextmanager
def _in_process_engine_loads(model):
    """While an engine loads: reuse training weights, skip class-level gradient checkpointing."""
    try:
        import vllm_metal.v1.model_lifecycle as lifecycle
    except ImportError:
        yield ()
        return
    from .utils import exempt_from_gradient_checkpointing

    original, original_vlm = lifecycle.mlx_lm_load_model, lifecycle.mlx_vlm_load_model
    outcomes, whole = [], []

    def shared(load_engine, lazy):
        # Lazy so that replaced checkpoint arrays are never read.
        engine_model, *rest = load_engine(True)
        source = _counterpart(engine_model, model)
        outcomes.append(_share_weights(_quantize_like(engine_model, source), source))
        if not outcomes[-1]:
            engine_model, *rest = load_engine(lazy)
            if _training_dtype(model) is not None:  # load_vllm gives vLLM this dtype for the KV cache
                from .loader import _convert_mlx_dtype

                _convert_mlx_dtype(engine_model, _training_dtype(model))
        return exempt_from_gradient_checkpointing(engine_model), *rest

    def load(model_path, lazy=False, **kwargs):
        return shared(lambda lazy: original(model_path, lazy=lazy, **kwargs), lazy)

    def load_vlm(model_path, lazy=False, **kwargs):
        whole.append(model_path)
        return shared(lambda lazy: (original_vlm(model_path, lazy=lazy, **kwargs),), lazy)[0]

    try:  # Gemma 4 serves vision from an mlx-vlm composite it loads itself, next to the mlx-lm text model.
        from vllm_metal.multimodal.gemma4.sidecar import Gemma4VisionSidecar
    except ImportError:
        Gemma4VisionSidecar = None
    original_sidecar = Gemma4VisionSidecar and Gemma4VisionSidecar.__dict__["load"]

    def load_sidecar(cls, model_path, **kwargs):
        try:
            return original_sidecar.__func__(cls, model_path, **{"load_composite": lambda path: load_vlm(path, lazy=True), **kwargs})
        finally:
            whole.clear()
    lifecycle.mlx_lm_load_model, lifecycle.mlx_vlm_load_model = load, load_vlm
    if Gemma4VisionSidecar is not None:
        Gemma4VisionSidecar.load = classmethod(load_sidecar)
    try:
        yield whole
        model._unsloth_vllm_shared = bool(outcomes) and all(outcomes)
    finally:
        lifecycle.mlx_lm_load_model, lifecycle.mlx_vlm_load_model = original, original_vlm
        if Gemma4VisionSidecar is not None:
            Gemma4VisionSidecar.load = original_sidecar


def _image_placeholders(engine):
    config = engine.llm_engine.vllm_config.model_config
    if config.multimodal_config is None or not config.multimodal_config.get_limit_per_prompt("image"):
        return None
    text = config.hf_config.get_text_config()
    found = {getattr(holder, f"{kind}_token_{end}", None) for holder in (config.hf_config, text)
             for kind in ("image", "video", "audio") for end in ("id", "index")}
    return tuple(sorted(i for i in found if type(i) is int and 0 <= i < text.vocab_size))


def load_vllm(model, *, max_seq_length, gpu_memory_utilization=0.5, max_lora_rank=64, enable_lora=True, seed=0):
    """In-process vllm-metal engine on ``model``'s checkpoint, sharing its weights."""
    if getattr(model, "_unsloth_full_finetuning", False):
        # The engine keeps the loaded base, which full fine-tuning replaces at every optimizer step.
        raise NotImplementedError(
            "Unsloth: `fast_inference=True` cannot be used together with `full_finetuning=True`. "
            "Workaround: disable fast_inference, or use parameter-efficient fine-tuning (LoRA)."
        )
    # In-process engine core: a spawned one re-imports the notebook or script's __main__.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    error = _metal_platform_error()
    if error is not None:
        raise ImportError(f"Unsloth MLX: fast_inference needs vLLM, but {error}. {_INSTALL_HINT}")
    from vllm import LLM

    source = getattr(model, "_src_path", None) or getattr(model, "_hf_repo", None)
    if not source:
        raise RuntimeError("Unsloth MLX: fast_inference needs a model loaded by FastLanguageModel.from_pretrained.")
    engine_kwargs = dict(
        model=str(source),
        max_model_len=int(max_seq_length),
        gpu_memory_utilization=float(gpu_memory_utilization),
        seed=seed,
        # The sampler's own distribution, as CUDA Unsloth reports it (vLLM's default is raw_logprobs).
        logprobs_mode="processed_logprobs",
        # Consent from_pretrained recorded; its loader scope has ended by now.
        trust_remote_code=bool(getattr(model, "_unsloth_trust_remote_code", False)),
    )
    if enable_lora:
        engine_kwargs.update(enable_lora=True, max_lora_rank=int(max_lora_rank), max_loras=1)
    model._unsloth_vllm_shared = False  # until this engine's in-process loads share every weight
    if os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] != "0":
        return LLM(**engine_kwargs)
    dtype = _training_dtype(model)
    if dtype is not None:
        # vllm-metal sizes its KV cache by this dtype.
        engine_kwargs["dtype"] = str(dtype).rsplit(".", 1)[-1]
    from .loader import _MLX_MODEL_FILE_TRUST

    token = _MLX_MODEL_FILE_TRUST.set(engine_kwargs["trust_remote_code"])
    try:
        with _in_process_engine_loads(model) as whole:
            engine = LLM(**engine_kwargs)
    finally:
        _MLX_MODEL_FILE_TRUST.reset(token)
    engine._unsloth_placeholder_ids = _image_placeholders(engine) if whole else None
    engine._unsloth_in_memory_lora = _serve_in_memory_loras(engine)
    return engine


@contextlib.contextmanager
def untruncated_logprobs():
    from vllm_metal.v1.model_runner import Sampler

    sample, apply_temperature = Sampler.sample, Sampler.apply_temperature
    scaled = []

    def record(*args, **kwargs):
        logits = apply_temperature(*args, **kwargs)
        scaled.append(logits.log_softmax(-1))  # before the filters edit logits in place
        return logits

    def reported(self, *args, **kwargs):
        scaled.clear()
        sampled, logprobs = sample(self, *args, **kwargs)
        return sampled, scaled.pop() if scaled and logprobs is not None else logprobs

    Sampler.sample, Sampler.apply_temperature = reported, staticmethod(record)
    try:
        yield
    finally:
        Sampler.sample, Sampler.apply_temperature = sample, staticmethod(apply_temperature)


def _serve_in_memory_loras(engine):
    """vllm-metal's adapter loader answers in-memory paths from _IN_MEMORY_LORAS; False without it."""
    try:
        from vllm_metal.v1.lora import worker_manager
    except ImportError:
        return False
    add_request = engine.llm_engine.add_request

    def checked_add_request(*args, lora_request=None, **kwargs):
        # Refuse here, where vLLM aborts cleanly: a load failing mid-step leaves the engine unusable.
        path = getattr(lora_request, "lora_path", "")
        if path.startswith(_IN_MEMORY_ROOT) and path not in _IN_MEMORY_LORAS:
            raise ValueError(
                "Unsloth MLX: this live LoRA request was released or replaced by a newer "
                "load_lora(load_tensors=True); call load_lora(load_tensors=True) again."
            )
        return add_request(*args, lora_request=lora_request, **kwargs)

    engine.llm_engine.add_request = checked_add_request
    original = worker_manager.load_peft_adapter
    if getattr(original, "_unsloth_in_memory", False):
        return True

    def load_peft_adapter(adapter_path, *, lora_id, lora_config=None, **kwargs):
        engine = _IN_MEMORY_LORAS.get(str(adapter_path))
        if engine is None:
            return original(adapter_path, lora_id=lora_id, lora_config=lora_config, **kwargs)
        adapter = engine._unsloth_live_lora[1]
        from vllm_metal.v1.lora.peft_loader import LoadedLoRA, LoRALayerWeightsMLX

        rank = max(int(a.shape[0]) for a, _, _ in adapter.values())
        if lora_config is not None and rank > lora_config.max_lora_rank:
            raise ValueError(f"LoRA rank {rank} is greater than max_lora_rank {lora_config.max_lora_rank}.")
        weights = {name: LoRALayerWeightsMLX(name, int(a.shape[0]), a, b, scaling) for name, (a, b, scaling) in adapter.items()}
        return LoadedLoRA(lora_id=lora_id, rank=rank, weights=weights)

    load_peft_adapter._unsloth_in_memory = True
    worker_manager.load_peft_adapter = load_peft_adapter
    return True


def plain_lora(model):
    """Whether all adapters are plain LoRA; DoRA, QAT, MoE expert LoRA and full fine-tuning keep MLX generation."""
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.lora import LoRALinear

    from .utils import iter_mlx_lora_modules

    modules = list(iter_mlx_lora_modules(model))
    trainable = (name.rsplit(".", 1)[-1] for name, _ in tree_flatten(model.trainable_parameters()))
    return bool(modules) and all(type(m) is LoRALinear for _, m in modules) and all(n in ("lora_a", "lora_b") for n in trainable)


def image_placeholders(model):
    from .utils import iter_mlx_lora_modules

    if any("language_model" not in name.split(".") for name, _ in iter_mlx_lora_modules(model)):
        return None
    return getattr(model.vllm_engine, "_unsloth_placeholder_ids", None)


_TRL_ENGINE_KNOBS = {
    "vllm_model_impl": "vllm", "vllm_enable_sleep_mode": False, "vllm_gpu_memory_utilization": 0.3,
    "vllm_max_model_length": None,
}


def rollout_engine(model, args, who):
    if not getattr(args, "use_vllm", False):
        return False
    if getattr(args, "vllm_mode", "colocate") != "colocate":
        raise NotImplementedError(f"Unsloth MLX {who}: vllm_mode='server' is not supported; the vLLM engine runs in-process.")
    if getattr(args, "vllm_tensor_parallel_size", 1) != 1 or getattr(args, "vllm_structured_outputs_regex", None):
        raise NotImplementedError(
            f"Unsloth MLX {who}: vllm_tensor_parallel_size > 1 and vllm_structured_outputs_regex are not supported."
        )
    defaults = {**_TRL_ENGINE_KNOBS, **{name: getattr(type(args), name) for name in _TRL_ENGINE_KNOBS if hasattr(type(args), name)}}
    changed = sorted(name for name, default in defaults.items() if getattr(args, name, default) != default)
    if changed:
        warnings.warn(
            f"Unsloth MLX {who}: {changed} have no effect; from_pretrained(fast_inference=True) builds the vLLM engine.",
            stacklevel=3,
        )
    if getattr(model, "vllm_engine", None) is None:
        raise ValueError(
            f"Unsloth MLX {who}: use_vllm samples with the vLLM engine that "
            "from_pretrained(fast_inference=True) starts when vllm-metal is installed; this model has none."
        )
    if not plain_lora(model):
        raise ValueError(
            f"Unsloth MLX {who}: use_vllm needs plain LoRA training; the vLLM engine keeps the loaded weights and "
            "applies only LoRA A/B, so full fine-tuning, DoRA, QAT, MoE expert LoRA and trained full modules "
            "sample on MLX."
        )
    if not getattr(model, "_unsloth_vllm_shared", False):
        raise ValueError(
            f"Unsloth MLX {who}: use_vllm needs an in-process vLLM engine that shares the training model's weights; "
            "this one loaded its own copy (a multiprocess engine, or a layout it could not match), so its base "
            f"differs from the one being trained and {who} samples on MLX."
        )
    return True


def generate_with_live_adapter(model, prompts, params):
    """Token ids the model's vLLM engine samples for each prompt under a snapshot of the live adapter, stop id included."""
    request = load_lora(model, load_tensors=True)
    try:
        outputs = model.vllm_engine.generate(
            [{"prompt_token_ids": list(prompt)} for prompt in prompts], params, lora_request=request, use_tqdm=False,
        )
    finally:
        release_lora(model, request)
    return [list(output.outputs[0].token_ids) for output in outputs]


def _live_adapter(model):
    """Live LoRA per module in PEFT layout (A = lora_a.T, B = lora_b.T, scale); None unless plain LoRA."""
    import mlx.core as mx

    from .utils import iter_mlx_lora_modules

    if not plain_lora(model):
        return None
    adapter = {name: (module.lora_a.T, module.lora_b.T, float(module.scale)) for name, module in iter_mlx_lora_modules(model)}
    mx.eval([array for a, b, _ in adapter.values() for array in (a, b)])
    return adapter


def attach_vllm_engine(model, engine):
    model.vllm_engine = engine
    model.fast_generate = engine.generate
    return model


def _scratch_dir(parent=None):
    global _scratch_root
    if parent is not None:
        return tempfile.mkdtemp(prefix=".unsloth_save_lora_", dir=parent)
    if _scratch_root is None:
        _scratch_root = tempfile.mkdtemp(prefix="unsloth_mlx_vllm_")
        atexit.register(shutil.rmtree, _scratch_root, True)
    return tempfile.mkdtemp(dir=_scratch_root)


def save_lora(model, save_directory):
    """Write the live LoRA in PEFT format, replacing adapter files of an earlier save."""
    target = os.path.abspath(os.fspath(save_directory))
    if os.path.exists(os.path.join(target, MLX_WEIGHTS_FILE)):
        raise ValueError(
            f"Unsloth MLX: {target!r} holds an MLX-format adapter ({MLX_WEIGHTS_FILE}); "
            "save_lora writes PEFT format, so pick another directory."
        )
    parent = os.path.dirname(target)
    os.makedirs(parent, exist_ok=True)
    scratch = _scratch_dir(parent)
    try:
        staged = os.path.join(scratch, "peft")
        model.save_lora_adapters(staged, adapter_format="peft")
        os.makedirs(target, exist_ok=True)
        from .utils import _inherit_target_permissions

        for name in os.listdir(staged):
            _inherit_target_permissions(os.path.join(staged, name), os.path.join(target, name))
            os.replace(os.path.join(staged, name), os.path.join(target, name))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return target


def _peft_dir(path, model, scratch=None):
    """A PEFT directory whose module names vllm-metal finds in the mlx-lm model."""
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Unsloth MLX: no LoRA adapter directory at {path!r}; save one with model.save_lora first.")
    config = getattr(model, "config", None)
    model_type = config.get("model_type") if isinstance(config, dict) else getattr(config, "model_type", None)
    model_type = model_type or getattr(model, "model_type", None)
    granite = model_type == "granitemoehybrid"  # PEFT has other names for its MLP than mlx-lm.
    is_peft = detect_adapter_format(path) == "peft"
    if is_peft and not granite:
        return path
    scratch = scratch or _scratch_dir()
    if is_peft:
        from .utils import _model_ties_output_to_embedding

        config = {"num_hidden_layers": 0, "tie_word_embeddings": _model_ties_output_to_embedding(model)}
        convert_peft_dir_to_mlx(path, os.path.join(scratch, "mlx"), config, dict(model.named_modules()))
        path = os.path.join(scratch, "mlx")
    converted = os.path.join(scratch, "vllm")
    names = dict(module_types={"lm_head": "linear"}) if granite else dict(model_type=model_type)
    convert_mlx_dir_to_peft(path, converted, **names)
    return converted


def load_lora(model, save_directory=None, load_tensors=False, lora_request_id=None):
    """A LoRARequest for the adapter saved at save_directory, or the live adapter when load_tensors."""
    if getattr(model, "vllm_engine", None) is None:
        raise RuntimeError(
            "Unsloth MLX: load_lora needs the vLLM engine that from_pretrained(fast_inference=True) "
            f"starts when vllm-metal is installed. {_INSTALL_HINT}"
        )
    from vllm.lora.request import LoRARequest

    adapter = _live_adapter(model) if load_tensors and getattr(model.vllm_engine, "_unsloth_in_memory_lora", False) else None
    if adapter is not None:
        # One live adapter per engine: vllm-metal keeps every request it served, so snapshots would pile up.
        if getattr(model.vllm_engine, "_unsloth_live_lora", None) is not None:
            release_lora(model, model.vllm_engine._unsloth_live_lora[0])
        path = next(_IN_MEMORY_PATHS)
    elif load_tensors:
        scratch = _scratch_dir()
        model.save_lora_adapters(os.path.join(scratch, "peft"), adapter_format="peft")
        path = _peft_dir(os.path.join(scratch, "peft"), model, scratch)
    else:
        if save_directory is None:
            raise ValueError("Unsloth MLX: load_lora needs save_directory unless load_tensors=True.")
        path = _peft_dir(os.path.abspath(os.fspath(save_directory)), model)
    # Every call advances the counter, explicit ids included, as on CUDA.
    request_id = next(_LORA_IDS)
    if lora_request_id is not None:
        request_id = int(lora_request_id)
    request = LoRARequest(str(request_id), request_id, path)
    if adapter is not None:
        model.vllm_engine._unsloth_live_lora = (request, adapter)
        _IN_MEMORY_LORAS[path] = model.vllm_engine
    return request


def release_lora(model, request):
    """Drop a request's adapter from the engine and delete its arrays or the directory Unsloth created."""
    model.vllm_engine.llm_engine.remove_lora(request.lora_int_id)
    if _IN_MEMORY_LORAS.pop(request.lora_path, None) is not None:
        model.vllm_engine._unsloth_live_lora = None
    if _scratch_root is not None and os.path.commonpath([_scratch_root, request.lora_path]) == _scratch_root:
        shutil.rmtree(os.path.dirname(request.lora_path), ignore_errors=True)
