# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import weakref
import torch

__all__ = [
    "resolve_text_parts",
    "effective_lm_head_weight",
    "capture_hidden_states",
    "run_frozen_target",
]

_NORM_NAMES = ("norm", "final_layernorm", "norm_f", "ln_f")


def _unwrap(model):
    seen = set()
    while id(model) not in seen:
        seen.add(id(model))
        get_base_model = getattr(model, "get_base_model", None)
        if callable(get_base_model):
            base = get_base_model()
            if base is not None and base is not model:
                model = base
                continue
        inner = getattr(getattr(model, "base_model", None), "model", None)
        if inner is not None and inner is not model and hasattr(model, "peft_config"):
            model = inner
            continue
    return model


def _has_layers(module):
    return isinstance(getattr(module, "layers", None), torch.nn.ModuleList)


_EFFECTIVE_HEAD_CACHE = weakref.WeakKeyDictionary()


def _tensor_key(t):
    # Inference tensors have no version counter; outside inference mode they cannot be mutated in place.
    version = None if t.is_inference() else t._version
    return (t.data_ptr(), version, t.dtype, t.device, tuple(t.shape))


_CHECKED_HEAD_BIAS = weakref.WeakKeyDictionary()
_DELTA_BLOCK_BYTES = 64 << 20


def _check_no_head_bias(lm_head, base_layer):
    """Speculative losses use the head weight only, so a nonzero bias is refused."""
    bias = getattr(base_layer, "bias", None)
    if bias is None:
        return
    # PEFT merges through `.data`, which does not bump `_version`: key on the merge state too.
    key = (_tensor_key(bias), bool(getattr(lm_head, "merged", False)), tuple(getattr(lm_head, "merged_adapters", ())))
    if _CHECKED_HEAD_BIAS.get(lm_head) == key:
        return
    if bool(bias.detach().ne(0).any()):
        raise NotImplementedError(
            "Unsloth: the target's lm_head has a nonzero bias (for example a merged lora_bias adapter); "
            "speculative training projects with the head weight only and does not support it."
        )
    _CHECKED_HEAD_BIAS[lm_head] = key


def effective_lm_head_weight(lm_head):
    """[V, H] head weight including active LoRA deltas."""
    lora_A = getattr(lm_head, "lora_A", None)
    get_base_layer = getattr(lm_head, "get_base_layer", None)
    if not isinstance(lora_A, torch.nn.ModuleDict) or not callable(get_base_layer):
        return lm_head.weight
    base_layer = get_base_layer()
    base_weight = base_layer.weight
    merged = bool(getattr(lm_head, "merged", False))
    _check_no_head_bias(lm_head, base_layer)
    if getattr(lm_head, "disable_adapters", False):
        if merged:
            raise NotImplementedError(
                "Unsloth: the target's lm_head has merged LoRA adapters but adapters are disabled; "
                "unmerge them (model.unmerge_adapter()) before speculative training."
            )
        return base_weight
    if merged:
        return base_weight
    active = getattr(lm_head, "active_adapters", None)
    if active is None:
        active = getattr(lm_head, "active_adapter", ())
    if isinstance(active, str):
        active = [active]
    active = tuple(a for a in active if a in lora_A)
    if not active:
        return base_weight
    for name in active:
        if name in (getattr(lm_head, "lora_variant", None) or {}) or \
                (getattr(lm_head, "use_dora", None) or {}).get(name, False):
            raise NotImplementedError(
                f"Unsloth: the target's lm_head adapter {name!r} uses a LoRA variant (e.g. DoRA); speculative "
                "training cannot project through it unmerged. Merge it (model.merge_adapter()) first."
            )
        if (getattr(lm_head, "lora_bias", None) or {}).get(name, False):
            raise NotImplementedError(
                f"Unsloth: the target's lm_head adapter {name!r} uses lora_bias = True, which speculative "
                "training does not support: drafts and teachers project with the head weight only, so the "
                "adapter's bias would be dropped. Train the lm_head adapter with lora_bias = False."
            )
    if not base_weight.is_floating_point() or base_weight.element_size() < 2:
        raise NotImplementedError(
            "Unsloth: the target's lm_head is quantized and carries an unmerged LoRA adapter; speculative "
            "training cannot project through it. Use an unquantized lm_head or merge the adapter."
        )
    key = (_tensor_key(base_weight),) + tuple(
        (name, float(lm_head.scaling[name]), _tensor_key(lora_A[name].weight), _tensor_key(lm_head.lora_B[name].weight))
        for name in active
    )
    cached = _EFFECTIVE_HEAD_CACHE.get(lm_head)
    if cached is not None and cached[0] == key:
        return cached[1]
    with torch.no_grad():
        # In place in the base dtype as PEFT's merge does: one result buffer plus one delta at a time, not several full-size fp32 temporaries.
        weight = base_weight.detach().clone()
        # Rows of the [out, in] view; fan_in_fan_out heads store the transpose.
        rows_view = weight.T if getattr(lm_head, "fan_in_fan_out", False) else weight
        for name in active:
            A = lora_A[name].weight.detach().to(weight.device)
            B = lm_head.lora_B[name].weight.detach().to(weight.device)
            scaling = lm_head.scaling[name]
            # Row blocks keep the delta's temporaries small; add_ rounds once into the base dtype.
            step = max(1, _DELTA_BLOCK_BYTES // max(1, A.shape[1] * 4))
            for s in range(0, B.shape[0], step):
                rows_view[s:s + step].add_((B[s:s + step] @ A) * scaling)
    _EFFECTIVE_HEAD_CACHE[lm_head] = (key, weight)
    return weight


def resolve_text_parts(model):
    """Locate the decoder stack, its final norm, embeddings, lm_head and text config."""
    top = _unwrap(model)
    backbone = None
    inner = getattr(top, "model", None)
    for candidate in (
        getattr(inner, "language_model", None),
        inner,
        getattr(top, "language_model", None),
        top,
    ):
        if candidate is not None and _has_layers(candidate):
            backbone = candidate
            break
    if backbone is None:
        raise ValueError(
            f"Unsloth: Could not find the decoder layers of `{type(model).__name__}` for speculative training."
        )
    final_norm = None
    for name in _NORM_NAMES:
        final_norm = getattr(backbone, name, None)
        if isinstance(final_norm, torch.nn.Module):
            break
        final_norm = None
    if final_norm is None:
        raise ValueError(
            f"Unsloth: Could not find the final norm of `{type(backbone).__name__}` inside `{type(model).__name__}`."
        )
    embed_tokens = getattr(backbone, "embed_tokens", None)
    if embed_tokens is None and hasattr(top, "get_input_embeddings"):
        embed_tokens = top.get_input_embeddings()
    lm_head = top.get_output_embeddings() if hasattr(top, "get_output_embeddings") else None
    if lm_head is None:
        lm_head = getattr(top, "lm_head", None)
    if embed_tokens is None or lm_head is None:
        raise ValueError(
            f"Unsloth: Could not find the embeddings or lm_head of `{type(model).__name__}`."
        )
    config = getattr(backbone, "config", None)
    if config is None:
        config = top.config
    if hasattr(config, "get_text_config"):
        config = config.get_text_config()
    return {
        "backbone"     : backbone,
        "final_norm"   : final_norm,
        "embed_tokens" : embed_tokens,
        "lm_head"      : lm_head,
        "config"       : config,
    }


def _init_draft_weight_on_cuda(layer, source, device, dtype, *, selected = False):
    """Initialize a new CPU module directly from rows on the destination GPU when the fp32 staging cast is exact."""
    initial = layer.weight
    supported = (torch.float32, torch.float16, torch.bfloat16)
    dtype = dtype or initial.dtype
    if not (type(source) in (torch.Tensor, torch.nn.Parameter) and source.is_cuda and source.layout == torch.strided
            and type(layer) in (torch.nn.Linear, torch.nn.Embedding) and source.device == torch.device(device)
            and initial.device.type == "cpu" and initial.dtype == torch.float32 and source.shape == initial.shape
            and source.dtype in supported and dtype in supported):
        return False
    # A boolean vocabulary selection already owns its storage. Otherwise take
    # a private copy even when the target uses the requested dtype.
    data = source.detach().to(dtype = dtype, copy = not selected, memory_format = torch.contiguous_format)
    layer.weight = torch.nn.Parameter(data, requires_grad = initial.requires_grad)
    return True


def _first_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)) and len(output) and isinstance(output[0], torch.Tensor):
        return output[0]
    return None


def _store(tensor):
    if tensor.is_inference():
        # Inference tensors cannot be saved for backward; a clone made outside inference mode can.
        with torch.inference_mode(False):
            return tensor.detach().clone()
    return tensor.detach()


@contextlib.contextmanager
def capture_hidden_states(model, layer_ids = (), final = True, embed = False):
    """Records the post-norm final state under 'final', decoder layer outputs by index, and the embedding output under 'embed' when embed is set."""
    parts = resolve_text_parts(model)
    backbone, layers = parts["backbone"], parts["backbone"].layers
    n_layers = len(layers)
    layer_ids = [int(i) for i in layer_ids]
    for i in layer_ids:
        if not -n_layers <= i < n_layers:
            raise ValueError(f"Unsloth: layer id {i} is out of range for {n_layers} decoder layers.")
    captured = {}
    norm_fired = [False]
    handles = []

    def layer_hook(key):
        def hook(module, args, output):
            tensor = _first_tensor(output)
            if tensor is not None:
                captured[key] = _store(tensor)
        return hook

    def norm_hook(module, args, output):
        tensor = _first_tensor(output)
        if tensor is not None:
            captured["final"] = _store(tensor)
            norm_fired[0] = True

    def backbone_pre_hook(module, args, kwargs = None):
        norm_fired[0] = False

    def backbone_hook(module, args, output):
        # Fast forwards (LlamaModel) skip norm hook; last_hidden_state post-norm in both paths.
        if not norm_fired[0]:
            tensor = _first_tensor(output)
            if tensor is not None:
                captured["final"] = _store(tensor)

    try:
        if embed:
            handles.append(parts["embed_tokens"].register_forward_hook(layer_hook("embed")))
        for i in layer_ids:
            handles.append(layers[i].register_forward_hook(layer_hook(i)))
        if final:
            handles.append(parts["final_norm"].register_forward_hook(norm_hook))
            handles.append(backbone.register_forward_pre_hook(backbone_pre_hook))
            handles.append(backbone.register_forward_hook(backbone_hook))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


_MULTIMODAL_KWARGS = (
    "pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw",
    "input_features", "mm_token_type_ids", "token_type_ids", "image_sizes",
)


def run_frozen_target(model, input_ids, attention_mask = None, layer_ids = (), embed = False, **kwargs):
    """No-grad target pass returning the capture dict, skipping the lm_head when possible."""
    parts = resolve_text_parts(model)
    multimodal = any(kwargs.get(name) is not None for name in _MULTIMODAL_KWARGS)
    with torch.no_grad(), capture_hidden_states(model, layer_ids = layer_ids, embed = embed) as captured:
        if not multimodal:
            try:
                parts["backbone"](
                    input_ids = input_ids,
                    attention_mask = attention_mask,
                    use_cache = False,
                    **kwargs,
                )
            except TypeError:
                multimodal = True
        if multimodal or "final" not in captured:
            model(
                input_ids = input_ids,
                attention_mask = attention_mask,
                use_cache = False,
                **kwargs,
            )
    return dict(captured)
