# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from typing import Any, List, Optional, Tuple, Union, Dict, Set, Callable
import torch
import torch.nn as nn
import os
import re
from .common import (
    TEMPORARY_PATCHES,
    torch_compile,
    flatten_for_elementwise_norm,
    unwrap_norm_weight,
    publish_to_modeling_module,
)
from .utils import (
    compile_with_eager_fallback,
    patch_function,
    process_output_options,
    KWARGS_TYPE,
    raise_error,
    ImageInput,
    PreTokenizedInput,
    TextInput,
    Cache,
    StaticCache,
    HybridCache,
    HAS_HYBRID_CACHE,
    Unpack,
    patch_function_past_key_values,
    dedent,
    restore_original,
    _get_unique_storage_name,
)
import inspect
import sys

_UNSLOTH_FLEX_ATTENTION_DISABLED = os.environ.get("UNSLOTH_ENABLE_FLEX_ATTENTION", "1") == "0"


def _storage_only_float_dtypes():
    """Float8 dtypes are storage formats, not compute, though is_floating_point is True."""
    names = ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz",
             "float8_e8m0fnu")
    return frozenset(
        dtype for dtype in (getattr(torch, name, None) for name in names)
        if dtype is not None
    )
pass

_STORAGE_ONLY_FLOAT_DTYPES = _storage_only_float_dtypes()


def _packed_compute_dtype(linear):
    """A packed base's `weight` decodes the whole matrix per read and, compiled, guards on the block type."""
    base = linear
    while base is not None:
        if "weight_packed" in getattr(base, "_parameters", ()):
            return getattr(base, "compute_dtype", None)
        base = getattr(base, "_modules", {}).get("base_layer")
    return None
pass


def _linear_boundary_dtype(module, *attr_names):
    """Dtype of the first float weight; None means no cast, not fp16."""
    for name in attr_names:
        module_or_param = getattr(module, name, None)
        if module_or_param is None: continue
        dtype = _packed_compute_dtype(module_or_param)
        if dtype is not None: return dtype
        weight = getattr(module_or_param, "weight", module_or_param)
        # Test quant_state before the dtype checks, since a float quant_storage passes them.
        if getattr(weight, "quant_state", None) is not None: continue
        dtype = getattr(weight, "dtype", None)
        if dtype is None or not dtype.is_floating_point: continue
        if dtype in _STORAGE_ONLY_FLOAT_DTYPES: continue
        return dtype
    return None
pass


def _to_boundary_dtype(x, dtype):
    """Not for forced outputs, where identity leaks float32: use _to_forced_output_dtype."""
    if dtype is None or x.dtype == dtype: return x
    return x.to(dtype)
pass


def _to_forced_output_dtype(x, dtype):
    """Forced fp32 output downcast; None means float16 since 4bit QLoRA echoes the input dtype."""
    if dtype is None: dtype = torch.float16
    if x.dtype == dtype: return x
    return x.to(dtype)
pass


def _publish_boundary_helpers(modeling_module):
    """Publish helpers to modeling_gemma3: compiled forwards import free names, else NameError."""
    publish_to_modeling_module(
        modeling_module,
        _linear_boundary_dtype  = _linear_boundary_dtype,
        _to_boundary_dtype      = _to_boundary_dtype,
        _to_forced_output_dtype = _to_forced_output_dtype,
    )
pass


# Other-family loads (UNSLOTH_MODEL_NAME) must not repatch Gemma 3 classes shared with live models.
_GEMMA3_FAMILY = re.compile(r"(?<![a-z0-9])(gemma3|gemma3_text|shieldgemma2)(?![a-z0-9])")


def _other_family_load():
    name = os.environ.get("UNSLOTH_MODEL_NAME", "").lower().replace("-", "_")
    return bool(name) and _GEMMA3_FAMILY.search(name) is None
pass


# Stash the original once (a re-stash records our forward) so a later flag "0" load can undo it.
def _patch_forced_float32(target_obj, attr_name, new_func, **kwargs):
    stashed = _get_unique_storage_name(target_obj, attr_name) in vars(target_obj)
    return patch_function(target_obj, attr_name, new_func, store_original = not stashed, **kwargs)
pass


def _undo_forced_float32(class_name, attr_name):
    # Not imported means never patched; do not import gemma3 for this.
    modeling = sys.modules.get("transformers.models.gemma3.modeling_gemma3")
    target_obj = getattr(modeling, class_name, None)
    if target_obj is None: return
    if _get_unique_storage_name(target_obj, attr_name) in vars(target_obj):
        restore_original(target_obj, attr_name)
pass


def _gemma3_causal_window_mask(q_len, kv_len, sliding_window, device):
    q_positions = torch.arange(q_len, device=device)[:, None] + (kv_len - q_len)
    k_positions = torch.arange(kv_len, device=device)[None, :]
    causal_mask = k_positions <= q_positions
    if sliding_window is not None:
        causal_mask &= k_positions > (q_positions - sliding_window)
    return causal_mask[None, None, :, :]


def _prepare_gemma3_sdpa_attention_mask(attention_mask, query_states, key_states, sliding_window=None):
    if attention_mask is None:
        if sliding_window is None: return None
        q_len, kv_len = query_states.shape[2], key_states.shape[2]
        # FA2 applies the window and cached-chunk offset in its kernel, but SDPA needs them explicit.
        if kv_len > sliding_window or (1 < q_len < kv_len):
            return _gemma3_causal_window_mask(q_len, kv_len, sliding_window, query_states.device)
        return None
    if attention_mask.dim() != 2:
        return attention_mask

    q_len = query_states.shape[2]
    kv_len = key_states.shape[2]
    mask_len = attention_mask.shape[-1]
    if mask_len < kv_len:
        pad = torch.ones(
            (attention_mask.shape[0], kv_len - mask_len),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        attention_mask = torch.cat((attention_mask, pad), dim=-1)
    elif mask_len > kv_len:
        attention_mask = attention_mask[:, -kv_len:]

    padding_mask = attention_mask[:, None, None, :].to(query_states.device) != 0
    if q_len == 1 and (sliding_window is None or kv_len <= sliding_window):
        return padding_mask
    return padding_mask & _gemma3_causal_window_mask(q_len, kv_len, sliding_window, query_states.device)


def _gemma3_rms_norm(x, weight, eps, out_dtype):
    # Inlined because nesting another compiled forward in prepare() broke Dynamo on older torch (unsloth#3535).
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    hidden_states_fp32 = x_fp32 * torch.rsqrt(variance + eps)
    output_fp32 = hidden_states_fp32 * (1.0 + weight.to(torch.float32))
    return output_fp32.to(out_dtype)


def _gemma3_prepare_compile(prepare):
    """Compile prepare() with emulate_precision_casts (when supported) so no-grad calls round like grad calls."""
    from packaging.version import Version
    from .common import UNSLOTH_COMPILE_DISABLE, _compile_or_fall_back, torch_compile_options
    try:
        import torch._inductor.config as inductor_config
        # torch 2.6 has emulate_precision_casts but its value range analysis rejects it; require 2.7.
        exact = hasattr(inductor_config, "emulate_precision_casts") and Version(Version(torch.__version__).base_version) >= Version("2.7.0")
    except Exception:
        exact = False
    if UNSLOTH_COMPILE_DISABLE or not exact or os.environ.get("UNSLOTH_GEMMA3_PREPARE_EXACT_CASTS", "1") == "0":
        return torch_compile(prepare, fullgraph = True, dynamic = True)
    options = {**torch_compile_options, "emulate_precision_casts": True}
    return _compile_or_fall_back(prepare, fullgraph = True, dynamic = True, options = options)


def _gemma3_norm_offloaded(norm, x):
    weight = getattr(norm, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.device != x.device: return True
    if norm._forward_pre_hooks: return True
    if "forward" not in vars(norm): return False
    # AlignDevicesHook without offload only moves inputs/outputs, so compiled prepare() is valid.
    hook = getattr(norm, "_hf_hook", None)
    hooks = getattr(hook, "hooks", None) or (hook,)
    return not all(type(h).__name__ == "AlignDevicesHook" and getattr(h, "offload", True) is False for h in hooks)


def _gemma3_use_norm_modules(attn, query_states, key_states):
    # Under an outer compile keep the traced path: these checks would only add guards.
    if torch.compiler.is_compiling(): return False
    return _gemma3_norm_offloaded(attn.q_norm, query_states) or _gemma3_norm_offloaded(attn.k_norm, key_states)


def _gemma3_prepare_through_norms(
    attn, apply_rotary_pos_emb, query_states, key_states, value_states,
    query_hidden_shape, kv_hidden_shape, position_embeddings, attention_mask, forced_float32,
):
    """Calls q_norm / k_norm so their offload hooks onload the weights; same math as prepare()."""
    if not (isinstance(position_embeddings, tuple) and len(position_embeddings) == 2):
        raise ValueError("Position embeddings not provided as (cos, sin) tuple to Gemma3Attention")
    query_states = query_states.view(query_hidden_shape)
    key_states   = key_states.view(kv_hidden_shape)
    value_states = value_states.view(kv_hidden_shape)
    if forced_float32:
        query_states, key_states, value_states = (t.to(torch.float32) for t in (query_states, key_states, value_states))
    query_states, key_states, value_states = (t.transpose(1, 2) for t in (query_states, key_states, value_states))
    query_states = attn.q_norm(query_states)
    key_states   = attn.k_norm(key_states)
    cos, sin = position_embeddings
    if forced_float32:
        fp16_max = torch.finfo(torch.float16).max
        query_states = torch.clamp(query_states.to(torch.float32), min = -fp16_max, max = fp16_max).to(torch.float16).to(torch.float32)
        key_states   = torch.clamp(key_states.to(torch.float32),   min = -fp16_max, max = fp16_max).to(torch.float16).to(torch.float32)
        cos, sin = cos.to(torch.float32), sin.to(torch.float32)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos = cos, sin = sin)
    if isinstance(attention_mask, torch.Tensor) and attention_mask.dtype != torch.bool:
        attention_mask = attention_mask.to(torch.float32 if forced_float32 else query_states.dtype)
    return (
        query_states.contiguous(),
        key_states.contiguous(),
        value_states.contiguous(),
        cos,
        sin,
        attention_mask,
    )


def _make_gemma3_attn_forwards(forward_function, has_cache_position):
    functions = []
    if has_cache_position:
        def forward_past_key_value(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_value=None, cache_position=None, **kwargs):
            return forward_function(self, hidden_states, position_embeddings, attention_mask, past_key_value, cache_position, **kwargs)
        def forward_past_key_values(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, cache_position=None, **kwargs):
            return forward_function(self, hidden_states, position_embeddings, attention_mask, past_key_values, cache_position, **kwargs)
    else:
        def forward_past_key_value(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_value=None, **kwargs):
            return forward_function(self, hidden_states, position_embeddings, attention_mask, past_key_value, kwargs.pop("cache_position", None), **kwargs)
        def forward_past_key_values(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
            return forward_function(self, hidden_states, position_embeddings, attention_mask, past_key_values, kwargs.pop("cache_position", None), **kwargs)
    functions.append(forward_past_key_value)
    functions.append(forward_past_key_values)
    return functions


def _resolve_truncation(padding, truncation, max_length):
    # HF truncates longest_first when max_length is set with padding=False and truncation unset.
    if truncation is not None:
        return truncation
    return "longest_first" if (max_length is not None and padding is False) else False
pass


def _fix_double_bos_and_pad(
    text_inputs, bos_token_id, pad_token_id, image_token_id,
    return_mm_token_type_ids, padding, padding_side, return_tensors,
    max_length = None, pad_to_multiple_of = None, model_max_length = None,
):
    # Gemma3 doubles BOS (chat template + tokenizer): strip it per row, then re-pad.
    n_rows = len(text_inputs["input_ids"])
    input_lens = [len(x) for x in text_inputs["input_ids"]]
    double_bos = [bos_token_id, bos_token_id]
    strip = [x[:2] == double_bos for x in text_inputs["input_ids"]]
    # Only input_ids-length fields are per-token; overflowing_tokens is excluded by name.
    non_aligned = {"overflowing_tokens", "overflow_to_sample_mapping", "num_truncated_tokens", "length"}
    per_token_keys = [
        k for k, v in text_inputs.items()
        if k not in non_aligned
        and isinstance(v, (list, tuple)) and len(v) == n_rows
        and all(isinstance(r, (list, tuple)) and len(r) == input_lens[i] for i, r in enumerate(v))
    ]
    for k in per_token_keys:
        text_inputs[k] = [r[1:] if strip[i] else r for i, r in enumerate(text_inputs[k])]
    if return_mm_token_type_ids:
        text_inputs["token_type_ids"] = [[int(y == image_token_id) for y in x] for x in text_inputs["input_ids"]]
        if "token_type_ids" not in per_token_keys: per_token_keys.append("token_type_ids")
    if padding not in (False, None, "do_not_pad"):
        if padding == "max_length" and max_length is not None:
            max_len = max_length
        elif padding == "max_length" and model_max_length is not None:
            max_len = model_max_length
        else:
            max_len = max((len(x) for x in text_inputs["input_ids"]), default = 0)
        if pad_to_multiple_of:
            max_len = -(-max_len // pad_to_multiple_of) * pad_to_multiple_of
        def fill_for(key):
            if key == "input_ids": return pad_token_id or 0
            if key == "special_tokens_mask": return 1
            sample = next((r for r in text_inputs[key] if r), None)
            return (0, 0) if (sample is not None and isinstance(sample[0], (tuple, list))) else 0
        def pad_seq(seq, fill):
            delta = max_len - len(seq)
            if delta <= 0: return list(seq)
            return ([fill]*delta + list(seq)) if padding_side == "left" else (list(seq) + [fill]*delta)
        for key in per_token_keys:
            fill = fill_for(key)
            text_inputs[key] = [pad_seq(x, fill) for x in text_inputs[key]]
    if "length" in text_inputs:
        text_inputs["length"] = [len(x) for x in text_inputs["input_ids"]]
    return text_inputs
pass


def _resolve_Gemma3ProcessorKwargs():
    """transformers 5.23+ aliases Gemma3ProcessorKwargs and warns on every access; 5.29 removes it."""
    import transformers.models.gemma3.processing_gemma3 as processing_gemma3
    kwargs_class = vars(processing_gemma3).get("Gemma3ProcessorKwargs", None)
    if kwargs_class is not None:
        return kwargs_class
    from transformers.processing_utils import ProcessingKwargs
    return ProcessingKwargs
pass


def patch_Gemma3Processor():
    import re
    try:
        import transformers.models.gemma3.processing_gemma3
        Gemma3ProcessorKwargs = _resolve_Gemma3ProcessorKwargs()
        from transformers.image_utils import make_nested_list_of_images
        from transformers.feature_extraction_utils import BatchFeature
        from transformers.utils import to_py_obj
    except Exception as e:
        return raise_error("Gemma3Processor.__call__", e)

    target_call = transformers.models.gemma3.processing_gemma3.Gemma3Processor.__call__
    target_params = inspect.signature(target_call).parameters
    has_videos = "videos" in target_params
    has_audio = "audio" in target_params

    def _gemma3_call_impl(
        self,
        images: ImageInput = None,
        text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]] = None,
        videos: ImageInput = None,
        audio: Any = None,
        **kwargs: Unpack[Gemma3ProcessorKwargs],
    ) -> BatchFeature:
        if text is None and images is None:
            raise ValueError("Provide at least one of `text` or `images`.")

        output_kwargs = self._merge_kwargs(
            Gemma3ProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        batched_images = None
        if images is not None:
            try:
                batched_images = make_nested_list_of_images(images)
            except ValueError as e:
                # Maybe it's texts and not images? Gemma3 defaults to images
                if text is None:
                    text = images
                    images = None
                else:
                    raise ValueError(e)
        pass
        if isinstance(text, str):
            text = [text]
        elif not isinstance(text, list) and not isinstance(text[0], str):
            raise ValueError("Invalid input text. Please provide a string, or a list of strings")

        # transformers >= 5.18 apply_chat_template asks for these to realign assistant masks past expanded images.
        return_text_replacement_offsets = output_kwargs["text_kwargs"].pop("return_text_replacement_offsets", False)
        text_replacement_offsets = [[] for _ in text] if isinstance(text, list) else []
        image_inputs = {}
        if images is not None:
            image_inputs = self.image_processor(batched_images, **output_kwargs["images_kwargs"])

            if not text:
                text = [" ".join([self.boi_token] * len(images)) for images in batched_images]

            if len(batched_images) != len(text):
                raise ValueError(
                    f"Received inconsistently sized batches of images ({len(batched_images)}) and text ({len(text)})."
                )

            # One pass, so original and expanded char spans can be reported like upstream's get_text_with_replacements.
            batch_num_crops = to_py_obj(image_inputs.pop("num_crops"))
            text_replacement_offsets = [[] for _ in text]
            boi_pattern = re.escape(self.boi_token)
            expanded_text = []
            # num_crops is per row, or flattened per image when rows hold different image counts: never drop a row.
            flat_crops = batch_num_crops if isinstance(batch_num_crops, (list, tuple)) else [batch_num_crops]
            # Two images beside a text-only row give two counts for two rows too: one plain count per image is flattened.
            per_image = sum(map(len, batched_images)) == len(flat_crops) and all(isinstance(n, int) for n in flat_crops)
            if per_image or len(flat_crops) != len(text):
                row_crops, first = [], 0
                for images_for_item in batched_images:
                    row_crops.append(list(flat_crops[first : first + len(images_for_item)]))
                    first += len(images_for_item)
                flat_crops = row_crops
            for batch_idx, (prompt, images_for_item) in enumerate(zip(text, batched_images)):
                num_crops_for_item = flat_crops[batch_idx] if batch_idx < len(flat_crops) else []
                matches = list(re.finditer(boi_pattern, prompt))

                if len(images_for_item) != len(matches):
                    raise ValueError(
                        f"Prompt contained {len(matches)} image tokens but received {len(images_for_item)} images."
                    )

                iterable_num_crops = num_crops_for_item

                if isinstance(num_crops_for_item, int):
                    if len(matches) > 0:
                        iterable_num_crops = [num_crops_for_item] + [0] * (len(matches) - 1)
                    else:
                        iterable_num_crops = []
                iterable_num_crops = list(iterable_num_crops)

                pieces, offsets, last, gained = [], [], 0, 0
                for k, m in enumerate(matches):
                    num = iterable_num_crops[k] if k < len(iterable_num_crops) else 0
                    if isinstance(num, int) and num > 0:
                        replacement = (
                            f"Here is the original image {self.full_image_sequence} and here are some crops to help you see better "
                            + " ".join([self.full_image_sequence] * num)
                        )
                    else:
                        replacement = self.full_image_sequence
                    start, end = m.span()
                    pieces.append(prompt[last:start])
                    pieces.append(replacement)
                    offsets.append({
                        "type": "image",
                        "span": (start, end),
                        "new_span": (start + gained, start + gained + len(replacement)),
                        "text": m.group(),
                        "replacement": replacement,
                    })
                    gained += len(replacement) - (end - start)
                    last = end
                pieces.append(prompt[last:])
                expanded_text.append("".join(pieces))
                text_replacement_offsets[batch_idx] = offsets
            text = expanded_text

        return_tensors = output_kwargs["text_kwargs"].pop("return_tensors", None)
        return_mm_token_type_ids = output_kwargs["text_kwargs"].pop("return_mm_token_type_ids", True)

        # Tokenize unpadded so the double-BOS strip cannot desync row lengths, then pad afterwards.
        padding = output_kwargs["text_kwargs"].pop("padding", False)
        padding_side = output_kwargs["text_kwargs"].pop("padding_side", None) or \
            getattr(self.tokenizer, "padding_side", "left")
        # Padding is dropped here, so pin the truncation HF would derive from the original padding.
        max_length = output_kwargs["text_kwargs"].get("max_length", None)
        output_kwargs["text_kwargs"]["truncation"] = _resolve_truncation(
            padding, output_kwargs["text_kwargs"].get("truncation", None), max_length)
        text_inputs = self.tokenizer(text=text, **output_kwargs["text_kwargs"])
        # Ignore the tokenizer's uninitialised model_max_length sentinel (~1e30).
        _mml = getattr(self.tokenizer, "model_max_length", None)
        if not (isinstance(_mml, int) and 0 < _mml < int(1e15)): _mml = None
        # transformers >= 5.15 sets processor.image_token_id to BOI; token_type_ids must mark the soft tokens.
        image_token_id = getattr(self.tokenizer, "image_token_id", None)
        if image_token_id is None: image_token_id = self.image_token_id
        text_inputs = _fix_double_bos_and_pad(
            text_inputs, self.tokenizer.bos_token_id, self.tokenizer.pad_token_id,
            image_token_id, return_mm_token_type_ids, padding, padding_side, return_tensors,
            max_length = max_length,
            pad_to_multiple_of = output_kwargs["text_kwargs"].get("pad_to_multiple_of", None),
            model_max_length = _mml,
        )
        out = BatchFeature(data={**text_inputs, **image_inputs}, tensor_type=return_tensors)
        if return_text_replacement_offsets:
            # Set after tensor conversion: a list of dicts per row is not a tensor.
            out["text_replacement_offsets"] = text_replacement_offsets
        return out
    pass

    if has_videos or has_audio:
        __call__ = _gemma3_call_impl
    else:
        def __call__(
            self,
            images: ImageInput = None,
            text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]] = None,
            **kwargs: Unpack[Gemma3ProcessorKwargs],
        ) -> BatchFeature:
            videos = kwargs.pop("videos", None)
            audio = kwargs.pop("audio", None)
            return _gemma3_call_impl(self, images=images, text=text, videos=videos, audio=audio, **kwargs)

    patch_function(transformers.models.gemma3.processing_gemma3.Gemma3Processor, "__call__", __call__, match_level="relaxed")
pass
TEMPORARY_PATCHES.append(patch_Gemma3Processor)


def patch_Gemma3ForConditionalGeneration_causal_mask():
    if _other_family_load(): return
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "0":
        _undo_forced_float32("Gemma3Model", "_update_causal_mask")
        _undo_forced_float32("Gemma3ForConditionalGeneration", "_update_causal_mask")
        return
    try:
        import transformers.models.gemma3.modeling_gemma3
        transformers.models.gemma3.modeling_gemma3.Gemma3Model
        transformers.models.gemma3.modeling_gemma3.Gemma3ForConditionalGeneration
    except Exception as e:
        return raise_error("Gemma3ForConditionalGeneration._update_causal_mask", e)

    def _update_causal_mask(
        self,
        attention_mask,
        token_type_ids,
        past_key_values,
        cache_position,
        input_tensor,
        is_training: bool = False,
    ):
        if self.config.text_config._attn_implementation == "flash_attention_2":
            return attention_mask

        if attention_mask is not None and attention_mask.dim() == 4:
            # A 4D mask is assumed to be already inverted and to need no slicing.
            return attention_mask

        using_static_cache = isinstance(past_key_values, StaticCache)
        min_dtype = torch.finfo(torch.float16).min
        inputs_lead_dim, sequence_length = input_tensor.shape[:2]
        if using_static_cache:
            target_length = past_key_values.get_max_cache_shape()
        elif HAS_HYBRID_CACHE and isinstance(past_key_values, HybridCache):
            # transformers 5.x removed HybridCache; the typing.Any fallback would raise in isinstance.
            target_length = past_key_values.get_max_cache_shape()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else cache_position[0] + sequence_length + 1
            )

        if attention_mask is not None and attention_mask.dim() == 4:
            return attention_mask

        causal_mask = torch.full(
            (sequence_length, target_length), fill_value=min_dtype, dtype=torch.float16, device=cache_position.device
        )

        if sequence_length != 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)

        causal_mask *= torch.arange(target_length, device=cache_position.device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(inputs_lead_dim, 1, -1, -1)

        if token_type_ids is not None and sequence_length != 1:
            token_type_mask = token_type_ids.unsqueeze(1) == token_type_ids.unsqueeze(2)
            token_type_mask[token_type_ids == 0] = False
            token_type_mask = token_type_mask.unsqueeze(1).to(causal_mask.device, dtype=torch.bool)
            causal_mask = causal_mask.clone()
            causal_mask[:, :, :, :sequence_length] = causal_mask[:, :, :, :sequence_length].masked_fill(
                token_type_mask, 0.0
            )

        if attention_mask is not None:
            causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
            mask_length = attention_mask.shape[-1]

            padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(causal_mask.device)
            padding_mask = padding_mask == 0
            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                padding_mask, min_dtype
            )

        return causal_mask
    pass
    if hasattr(transformers.models.gemma3.modeling_gemma3, "Gemma3Model"):
        _patch_forced_float32(transformers.models.gemma3.modeling_gemma3.Gemma3Model, "_update_causal_mask", _update_causal_mask)
    else:
        _patch_forced_float32(transformers.models.gemma3.modeling_gemma3.Gemma3ForConditionalGeneration, "_update_causal_mask", _update_causal_mask)
pass
TEMPORARY_PATCHES.append(patch_Gemma3ForConditionalGeneration_causal_mask)


def patch_Gemma3TextScaledWordEmbedding():
    if _other_family_load(): return
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "0":
        return _undo_forced_float32("Gemma3TextScaledWordEmbedding", "forward")
    try:
        import transformers.models.gemma3.modeling_gemma3
        transformers.models.gemma3.modeling_gemma3.Gemma3TextScaledWordEmbedding
    except Exception as e:
        return raise_error("Gemma3ForConditionalGeneration._update_causal_mask", e)

    def forward(self, input_ids: torch.Tensor):
        input_embeds = torch.nn.functional.embedding(
            input_ids,
            weight = self.weight,
            padding_idx = self.padding_idx,
        )
        # A bf16 weight here means a model loaded outside Unsloth in this process.
        if self.weight.dtype == torch.bfloat16:
            return input_embeds * self.embed_scale.to(self.weight.dtype)
        return input_embeds.to(torch.float32) * self.embed_scale
    pass
    _patch_forced_float32(transformers.models.gemma3.modeling_gemma3.Gemma3TextScaledWordEmbedding, "forward", forward, fullgraph = True)
pass
TEMPORARY_PATCHES.append(patch_Gemma3TextScaledWordEmbedding)


def patch_Gemma3TextConfig_bidirectional_window():
    # Saving the converted sliding_window (w // 2 + 1) would halve the window on every reload.
    try:
        from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
    except Exception as e:
        return raise_error("Gemma3TextConfig", e)
    if "to_dict" in Gemma3TextConfig.__dict__:
        return
    if "use_bidirectional_attention" not in inspect.signature(Gemma3TextConfig.__init__).parameters:
        return

    def to_dict(self):
        output = super(Gemma3TextConfig, self).to_dict()
        window = output.get("sliding_window")
        if getattr(self, "use_bidirectional_attention", False) and isinstance(window, int):
            output["sliding_window"] = (window - 1) * 2
        return output
    to_dict._unsloth_patched = True
    Gemma3TextConfig.to_dict = to_dict
pass
TEMPORARY_PATCHES.append(patch_Gemma3TextConfig_bidirectional_window)


# Module-level so `torch.finfo` stays out of the graph.
_GEMMA3_FP16_MAX = float(torch.finfo(torch.float16).max)
_GEMMA3_FP16_MIN = float(torch.finfo(torch.float16).min)


# All Gemma3 RMSNorms share this kernel; a Tensor weight and rank 2 input keep Dynamo guards few.
def _gemma3_rms_norm_float32(hidden_states_2d, weight_1d, eps):
    x_fp32 = hidden_states_2d.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim = True)
    hidden_states_fp32 = x_fp32 * torch.rsqrt(variance + eps)
    # weight may be bf16; cast for the (1.0 + weight) op.
    output_fp32 = hidden_states_fp32 * (1.0 + weight_1d.to(torch.float32))
    clamped_output_fp32 = torch.clamp(output_fp32, min = _GEMMA3_FP16_MIN, max = _GEMMA3_FP16_MAX)
    return clamped_output_fp32.to(torch.float16)
pass

# Under `fullgraph = True` cache exhaustion raises; this wrapper falls back to eager.
_gemma3_rms_norm_float32 = compile_with_eager_fallback(_gemma3_rms_norm_float32, "Gemma3RMSNorm.forward (float32)")


def _gemma3_rms_norm_generic(hidden_states_2d, weight_1d, eps):
    x_fp32 = hidden_states_2d.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim = True)
    hidden_states_fp32 = x_fp32 * torch.rsqrt(variance + eps)
    output_fp32 = hidden_states_fp32 * (1.0 + weight_1d.to(torch.float32))
    return output_fp32.to(hidden_states_2d.dtype)
pass

_gemma3_rms_norm_generic = compile_with_eager_fallback(_gemma3_rms_norm_generic, "Gemma3RMSNorm.forward (generic)")


def _match_gemma3_norm_param(norm_cls, _gemma3_rms_norm_forward):
    """transformers 5.28 renamed `x` to `hidden_states`; patch_function refuses another name."""
    if "hidden_states" not in inspect.signature(norm_cls.forward).parameters:
        return _gemma3_rms_norm_forward
    # Compiled cache copies this source, so publish the closure under its name.
    publish_to_modeling_module(
        sys.modules[norm_cls.__module__], _gemma3_rms_norm_forward = _gemma3_rms_norm_forward
    )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _gemma3_rms_norm_forward(self, hidden_states)
    return forward
pass


def patch_Gemma3RMSNorm():
    if _other_family_load(): return
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "0": return
    try:
        import transformers.models.gemma3.modeling_gemma3
        transformers.models.gemma3.modeling_gemma3.Gemma3RMSNorm
    except Exception as e:
        return raise_error("Gemma3RMSNorm.forward", e)

    publish_to_modeling_module(
        transformers.models.gemma3.modeling_gemma3,
        flatten_for_elementwise_norm = flatten_for_elementwise_norm,
        unwrap_norm_weight           = unwrap_norm_weight,
        _gemma3_rms_norm_float32     = _gemma3_rms_norm_float32,
        _gemma3_rms_norm_generic     = _gemma3_rms_norm_generic,
    )

    def forward(self, x): # x can be fp32 (from embeddings) or fp16 (from MLP/Attn)
        x_2d, shape = flatten_for_elementwise_norm(x)
        weight = unwrap_norm_weight(self.weight)
        # Only Unsloth loads take the fp32 path; norms of models loaded without Unsloth keep the input dtype.
        if weight.dtype == torch.float16 or getattr(self, "_pre_set_compute_dtype", None) is torch.float32:
            out = _gemma3_rms_norm_float32(x_2d, weight, self.eps)
        else:
            out = _gemma3_rms_norm_generic(x_2d, weight, self.eps)
        return out.reshape(shape)
    pass
    # Not `fullgraph`: compiling this wrapper too would put `self` back into the guards.
    norm_cls = transformers.models.gemma3.modeling_gemma3.Gemma3RMSNorm
    patch_function(norm_cls, "forward", _match_gemma3_norm_param(norm_cls, forward))
pass
TEMPORARY_PATCHES.append(patch_Gemma3RMSNorm)


def patch_Gemma3MLP():
    if _other_family_load(): return
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "0":
        return _undo_forced_float32("Gemma3MLP", "forward")
    try:
        import transformers.models.gemma3.modeling_gemma3
        transformers.models.gemma3.modeling_gemma3.Gemma3MLP
    except Exception as e:
        return raise_error("Gemma3MLP.forward", e)

    _publish_boundary_helpers(transformers.models.gemma3.modeling_gemma3)

    def forward(self, x): # x is fp16 from RMSNorm, or fp32 once full finetuning upcasts
        # Full finetuning upcasts these Linears to fp32, while RMSNorm may emit fp16.
        boundary_dtype = _linear_boundary_dtype(self, "gate_proj", "up_proj", "down_proj")
        x = _to_boundary_dtype(x, boundary_dtype)
        gate_proj_out = self.gate_proj(x)
        up_proj_out = self.up_proj(x)

        gate_proj_fp32 = gate_proj_out.to(torch.float32)
        up_proj_fp32 = up_proj_out.to(torch.float32)
        activated_fp32 = self.act_fn(gate_proj_fp32)
        intermediate_fp32 = activated_fp32 * up_proj_fp32

        # An unknown weight dtype still means fp16 here, because intermediate_fp32 is the upcast.
        intermediate = _to_forced_output_dtype(intermediate_fp32, boundary_dtype)
        down_proj_out = self.down_proj(intermediate)
        return down_proj_out
    pass
    _patch_forced_float32(transformers.models.gemma3.modeling_gemma3.Gemma3MLP, "forward", forward, fullgraph = False)
pass
TEMPORARY_PATCHES.append(patch_Gemma3MLP)


def patch_Gemma3MultiModalProjector():
    if _other_family_load(): return
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "0":
        return _undo_forced_float32("Gemma3MultiModalProjector", "forward")
    try:
        import transformers.models.gemma3.modeling_gemma3
        transformers.models.gemma3.modeling_gemma3.Gemma3MultiModalProjector
    except Exception as e:
        return raise_error("Gemma3MultiModalProjector.forward", e)

    _publish_boundary_helpers(transformers.models.gemma3.modeling_gemma3)

    def forward(self, vision_outputs: torch.Tensor):
        batch_size, _, hidden_size = vision_outputs.shape

        reshaped_vision_outputs = vision_outputs.transpose(1, 2)
        reshaped_vision_outputs = reshaped_vision_outputs.reshape(
            batch_size, hidden_size, self.patches_per_image, self.patches_per_image
        )
        reshaped_vision_outputs = reshaped_vision_outputs.contiguous()

        pooled_vision_outputs = self.avg_pool(reshaped_vision_outputs)
        pooled_vision_outputs = pooled_vision_outputs.flatten(2)
        pooled_vision_outputs = pooled_vision_outputs.transpose(1, 2)

        normed_vision_outputs = self.mm_soft_emb_norm(pooled_vision_outputs)
        # mm_soft_emb_norm emits fp16, but full finetuning has an fp32 weight and no autocast.
        normed_vision_outputs = _to_boundary_dtype(
            normed_vision_outputs, _linear_boundary_dtype(self, "mm_input_projection_weight")
        )
        projected_vision_outputs = torch.matmul(normed_vision_outputs, self.mm_input_projection_weight)
        return projected_vision_outputs.type_as(vision_outputs)
    pass
    _patch_forced_float32(transformers.models.gemma3.modeling_gemma3.Gemma3MultiModalProjector, "forward", forward)
pass
TEMPORARY_PATCHES.append(patch_Gemma3MultiModalProjector)


def patch_Gemma3Attention():
    if _other_family_load(): return
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "0": return
    try:
        import transformers.models.gemma3.modeling_gemma3
        transformers.models.gemma3.modeling_gemma3.Gemma3Attention
        from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb, ALL_ATTENTION_FUNCTIONS, eager_attention_forward
    except Exception as e:
        return raise_error("Gemma3Attention.forward", e)

    _publish_boundary_helpers(transformers.models.gemma3.modeling_gemma3)
    torch_jit_is_tracing = torch.jit.is_tracing
    from .sdpa_gqa import has_packed_documents, make_gqa_sdpa, make_packed_sdpa
    gqa_sdpa = make_gqa_sdpa()
    packed_sdpa = make_packed_sdpa(gqa_sdpa, _gemma3_causal_window_mask, _prepare_gemma3_sdpa_attention_mask)

    def prepare(
        hidden_states,
        query_states_fp16,
        key_states_fp16,
        value_states_fp16,
        query_hidden_shape,
        kv_hidden_shape,
        position_embeddings,
        attention_mask,
        q_norm,
        k_norm,
    ):
        # (bsz, num_specific_heads, q_len, head_dim)
        query_states_fp32 = query_states_fp16.view(query_hidden_shape).to(torch.float32).transpose(1, 2)
        key_states_fp32   = key_states_fp16.view(kv_hidden_shape).to(torch.float32).transpose(1, 2)
        value_states_fp32 = value_states_fp16.view(kv_hidden_shape).to(torch.float32).transpose(1, 2)

        # Clamp and emit fp16 to match patch_Gemma3RMSNorm.
        fp16_max = torch.finfo(torch.float16).max
        query_norm_out_fp16 = _gemma3_rms_norm(query_states_fp32, q_norm.weight, q_norm.eps, torch.float32)
        key_norm_out_fp16   = _gemma3_rms_norm(key_states_fp32,   k_norm.weight, k_norm.eps, torch.float32)
        query_norm_out_fp16 = torch.clamp(query_norm_out_fp16, min=-fp16_max, max=fp16_max).to(torch.float16)
        key_norm_out_fp16   = torch.clamp(key_norm_out_fp16,   min=-fp16_max, max=fp16_max).to(torch.float16)

        query_states_fp32 = query_norm_out_fp16.to(torch.float32)
        key_states_fp32   = key_norm_out_fp16.to(torch.float32)

        if not (isinstance(position_embeddings, tuple) and len(position_embeddings) == 2):
            raise ValueError("Position embeddings not provided as (cos, sin) tuple to Gemma3Attention")

        cos, sin = position_embeddings
        cos_fp32 = cos.to(torch.float32)
        sin_fp32 = sin.to(torch.float32)
        query_states_fp32, key_states_fp32 = apply_rotary_pos_emb(query_states_fp32, key_states_fp32, cos = cos_fp32, sin = sin_fp32)

        attn_mask_for_sdpa = attention_mask
        if isinstance(attn_mask_for_sdpa, torch.Tensor) and attn_mask_for_sdpa.dtype != torch.bool:
            attn_mask_for_sdpa = attn_mask_for_sdpa.to(torch.float32)
        return (
            query_states_fp32.contiguous(),
            key_states_fp32.contiguous(),
            value_states_fp32.contiguous(),
            cos_fp32,
            sin_fp32,
            attn_mask_for_sdpa,
        )
    pass
    prepare = _gemma3_prepare_compile(prepare)

    def forward_function(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: KWARGS_TYPE,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.shape
        input_shape = hidden_states.shape[:-1]

        num_heads = getattr(self, "num_heads", self.config.num_attention_heads)
        num_key_value_heads = getattr(self, "num_key_value_heads", self.config.num_key_value_heads)
        head_dim = self.head_dim

        query_hidden_shape = (bsz, q_len, num_heads, head_dim)
        kv_hidden_shape    = (bsz, q_len, num_key_value_heads, head_dim)

        # RMSNorm emits fp16, but full finetuning upcasts the projection weights to fp32.
        boundary_dtype = _linear_boundary_dtype(self, "q_proj", "k_proj", "v_proj", "o_proj")
        hidden_states = _to_boundary_dtype(hidden_states, boundary_dtype)
        query_states_fp16 = self.q_proj(hidden_states)
        key_states_fp16   = self.k_proj(hidden_states)
        value_states_fp16 = self.v_proj(hidden_states)

        """ ####### REPLACED WITH TORCH_COMPILED_MODULE
        query_states_fp32 = query_states_fp16.view(query_hidden_shape).to(torch.float32).transpose(1, 2)
        key_states_fp32   = key_states_fp16.view(kv_hidden_shape).to(torch.float32).transpose(1, 2)
        value_states_fp32 = value_states_fp16.view(kv_hidden_shape).to(torch.float32).transpose(1, 2) # V for attention also fp32

        # 3. Normalization (q_norm, k_norm are RMSNorms)
        query_norm_out_fp16 = self.q_norm(query_states_fp32)
        key_norm_out_fp16   = self.k_norm(key_states_fp32)

        query_states_fp32 = query_norm_out_fp16.to(torch.float32)
        key_states_fp32   = key_norm_out_fp16.to(torch.float32)

        # 4. Rotary Positional Embeddings in fp32
        if not (isinstance(position_embeddings, tuple) and len(position_embeddings) == 2):
            raise ValueError("Position embeddings not provided as (cos, sin) tuple to Gemma3Attention")

        cos, sin = position_embeddings
        cos_fp32 = cos.to(torch.float32)
        sin_fp32 = sin.to(torch.float32)
        query_states_fp32, key_states_fp32 = apply_rotary_pos_emb(query_states_fp32, key_states_fp32, cos = cos_fp32, sin = sin_fp32)
        """
        (
            query_states_fp32,
            key_states_fp32,
            value_states_fp32,
            cos_fp32,
            sin_fp32,
            attn_mask_for_sdpa,
        ) = _gemma3_prepare_through_norms(
            self, apply_rotary_pos_emb, query_states_fp16, key_states_fp16, value_states_fp16,
            query_hidden_shape, kv_hidden_shape, position_embeddings, attention_mask, forced_float32 = True,
        ) if _gemma3_use_norm_modules(self, query_states_fp16, key_states_fp16) else prepare(
            hidden_states,
            query_states_fp16,
            key_states_fp16,
            value_states_fp16,
            query_hidden_shape,
            kv_hidden_shape,
            position_embeddings,
            attention_mask,
            self.q_norm,
            self.k_norm,
        )

        if past_key_value is not None:
            cache_kwargs = {
                "sin": sin_fp32, "cos": cos_fp32, "cache_position": cache_position
            }
            if hasattr(self, "sliding_window") and self.sliding_window is not None:
                 cache_kwargs["sliding_window"] = self.sliding_window
            key_states_fp32, value_states_fp32 = past_key_value.update(
                key_states_fp32, value_states_fp32, self.layer_idx, cache_kwargs
            )

        """ ####### REPLACED WITH TORCH_COMPILED_MODULE
        attn_mask_for_sdpa = attention_mask
        if attn_mask_for_sdpa is not None and attn_mask_for_sdpa.dtype != torch.bool:
            attn_mask_for_sdpa = attn_mask_for_sdpa.to(torch.float32)
        """
        attn_impl = getattr(self.config, "_attn_implementation", "sdpa")
        if _UNSLOTH_FLEX_ATTENTION_DISABLED:
            attn_impl = "sdpa"
        if attn_impl == "flex_attention":
            attention_interface = ALL_ATTENTION_FUNCTIONS[attn_impl]
            attn_output_fp32, attn_weights = attention_interface(
                self,
                query_states_fp32,
                key_states_fp32,
                value_states_fp32,
                attn_mask_for_sdpa,
                dropout = self.attention_dropout if self.training else 0.0,
                scaling = getattr(self, "scaling", None),
                sliding_window = getattr(self, "sliding_window", None),
                **kwargs,
            )
        elif (
            past_key_value is None and getattr(self, "is_causal", True)
            and has_packed_documents(kwargs.get("packed_seq_lengths"), bsz)
        ):
            # attention_mask, not its per layer cast: the packed mask check is cached on the tensor.
            attn_output_fp32 = packed_sdpa(
                query_states_fp32, key_states_fp32, value_states_fp32, attention_mask, kwargs["packed_seq_lengths"],
                getattr(self, "sliding_window", None), self.attention_dropout if self.training else 0.0,
                getattr(self, "scaling", None), getattr(self, "num_key_value_groups", 1) or 1,
            )
            attn_weights = None
        else:
            attn_mask_for_sdpa = _prepare_gemma3_sdpa_attention_mask(
                attn_mask_for_sdpa,
                query_states_fp32,
                key_states_fp32,
                getattr(self, "sliding_window", None),
            )
            is_causal = query_states_fp32.shape[2] > 1 and attn_mask_for_sdpa is None and getattr(self, "is_causal", True)
            # During jit tracing shapes are tensors, so is_causal may be a tensor; SDPA needs a bool.
            if torch_jit_is_tracing() and isinstance(is_causal, torch.Tensor): is_causal = is_causal.item()
            attn_output_fp32 = gqa_sdpa(
                query_states_fp32.contiguous(),
                key_states_fp32.contiguous(),
                value_states_fp32.contiguous(),
                attn_mask_for_sdpa,
                self.attention_dropout if self.training else 0.0,
                is_causal,
                getattr(self, "scaling", None),
                getattr(self, "num_key_value_groups", 1) or 1,
            )
            attn_weights = None

        # SDPA returns (bsz, heads, q_len, head_dim); flex_attention returns (bsz, q_len, heads, head_dim).
        if attn_impl != "flex_attention":
            attn_output_fp32 = attn_output_fp32.transpose(1, 2).contiguous()

        attn_output_fp32 = attn_output_fp32.reshape(bsz, q_len, -1)

        # Cast to fp16 unless full finetuning made the weights fp32, which would crash o_proj.
        attn_output_fp16 = _to_forced_output_dtype(attn_output_fp32, boundary_dtype)

        attn_output_projected = self.o_proj(attn_output_fp16)

        return attn_output_projected, attn_weights
    pass

    has_cache_position = "cache_position" in inspect.signature(
        transformers.models.gemma3.modeling_gemma3.Gemma3Attention.forward
    ).parameters
    functions = _make_gemma3_attn_forwards(forward_function, has_cache_position)
    patch_function_past_key_values(transformers.models.gemma3.modeling_gemma3.Gemma3Attention, "forward", functions, match_level="relaxed")
pass
TEMPORARY_PATCHES.append(patch_Gemma3Attention)


def patch_Gemma3RMSNorm_generic():
    # Needed since torch.compile cannot trace through q_norm, k_norm in prepare.
    if _other_family_load(): return
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1": return
    try:
        import transformers.models.gemma3.modeling_gemma3
        transformers.models.gemma3.modeling_gemma3.Gemma3RMSNorm
    except Exception as e:
        return raise_error("Gemma3RMSNorm.forward", e)

    publish_to_modeling_module(
        transformers.models.gemma3.modeling_gemma3,
        flatten_for_elementwise_norm = flatten_for_elementwise_norm,
        unwrap_norm_weight           = unwrap_norm_weight,
        _gemma3_rms_norm_generic     = _gemma3_rms_norm_generic,
    )

    def forward(self, x):
        x_2d, shape = flatten_for_elementwise_norm(x)
        out = _gemma3_rms_norm_generic(x_2d, unwrap_norm_weight(self.weight), self.eps)
        return out.reshape(shape)
    pass
    norm_cls = transformers.models.gemma3.modeling_gemma3.Gemma3RMSNorm
    patch_function(norm_cls, "forward", _match_gemma3_norm_param(norm_cls, forward))
pass
TEMPORARY_PATCHES.append(patch_Gemma3RMSNorm_generic)


def patch_Gemma3Attention_generic():
    if _other_family_load(): return
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1": return
    try:
        import transformers.models.gemma3.modeling_gemma3
        transformers.models.gemma3.modeling_gemma3.Gemma3Attention
        from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb, ALL_ATTENTION_FUNCTIONS, eager_attention_forward
    except Exception as e:
        return raise_error("Gemma3Attention.forward", e)

    _publish_boundary_helpers(transformers.models.gemma3.modeling_gemma3)
    torch_jit_is_tracing = torch.jit.is_tracing
    from .sdpa_gqa import has_packed_documents, make_gqa_sdpa, make_packed_sdpa
    gqa_sdpa = make_gqa_sdpa()
    packed_sdpa = make_packed_sdpa(gqa_sdpa, _gemma3_causal_window_mask, _prepare_gemma3_sdpa_attention_mask)

    def prepare(
        hidden_states,
        query_states_fp16,
        key_states_fp16,
        value_states_fp16,
        query_hidden_shape,
        kv_hidden_shape,
        position_embeddings,
        attention_mask,
        q_norm,
        k_norm,
    ):
        # (bsz, num_specific_heads, q_len, head_dim)
        query_states_fp32 = query_states_fp16.view(query_hidden_shape).transpose(1, 2)
        key_states_fp32   = key_states_fp16.view(kv_hidden_shape).transpose(1, 2)
        value_states_fp32 = value_states_fp16.view(kv_hidden_shape).transpose(1, 2)

        # Output dtype mirrors the input to match patch_Gemma3RMSNorm_generic.
        query_norm_out_fp16 = _gemma3_rms_norm(query_states_fp32, q_norm.weight, q_norm.eps, query_states_fp32.dtype)
        key_norm_out_fp16   = _gemma3_rms_norm(key_states_fp32,   k_norm.weight, k_norm.eps, key_states_fp32.dtype)

        query_states_fp32 = query_norm_out_fp16
        key_states_fp32   = key_norm_out_fp16

        if not (isinstance(position_embeddings, tuple) and len(position_embeddings) == 2):
            raise ValueError("Position embeddings not provided as (cos, sin) tuple to Gemma3Attention")

        cos, sin = position_embeddings
        cos_fp32 = cos
        sin_fp32 = sin
        query_states_fp32, key_states_fp32 = apply_rotary_pos_emb(query_states_fp32, key_states_fp32, cos = cos_fp32, sin = sin_fp32)

        attn_mask_for_sdpa = attention_mask
        if isinstance(attn_mask_for_sdpa, torch.Tensor) and attn_mask_for_sdpa.dtype != torch.bool:
            attn_mask_for_sdpa = attn_mask_for_sdpa
            attn_mask_for_sdpa = attn_mask_for_sdpa.to(query_states_fp32.dtype)
        return (
            query_states_fp32.contiguous(),
            key_states_fp32.contiguous(),
            value_states_fp32.contiguous(),
            cos_fp32,
            sin_fp32,
            attn_mask_for_sdpa,
        )
    pass
    prepare = _gemma3_prepare_compile(prepare)

    def forward_function(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: KWARGS_TYPE,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.shape
        input_shape = hidden_states.shape[:-1]

        num_heads = getattr(self, "num_heads", self.config.num_attention_heads)
        num_key_value_heads = getattr(self, "num_key_value_heads", self.config.num_key_value_heads)
        head_dim = self.head_dim

        query_hidden_shape = (bsz, q_len, num_heads, head_dim)
        kv_hidden_shape    = (bsz, q_len, num_key_value_heads, head_dim)

        # RMSNorm emits fp16, but full finetuning upcasts the projection weights to fp32.
        boundary_dtype = _linear_boundary_dtype(self, "q_proj", "k_proj", "v_proj", "o_proj")
        hidden_states = _to_boundary_dtype(hidden_states, boundary_dtype)
        query_states_fp16 = self.q_proj(hidden_states)
        key_states_fp16   = self.k_proj(hidden_states)
        value_states_fp16 = self.v_proj(hidden_states)

        """ ####### REPLACED WITH TORCH_COMPILED_MODULE
        query_states_fp32 = query_states_fp16.view(query_hidden_shape).to(torch.float32).transpose(1, 2)
        key_states_fp32   = key_states_fp16.view(kv_hidden_shape).to(torch.float32).transpose(1, 2)
        value_states_fp32 = value_states_fp16.view(kv_hidden_shape).to(torch.float32).transpose(1, 2) # V for attention also fp32

        # 3. Normalization (q_norm, k_norm are RMSNorms)
        query_norm_out_fp16 = self.q_norm(query_states_fp32)
        key_norm_out_fp16   = self.k_norm(key_states_fp32)

        query_states_fp32 = query_norm_out_fp16.to(torch.float32)
        key_states_fp32   = key_norm_out_fp16.to(torch.float32)

        # 4. Rotary Positional Embeddings in fp32
        if not (isinstance(position_embeddings, tuple) and len(position_embeddings) == 2):
            raise ValueError("Position embeddings not provided as (cos, sin) tuple to Gemma3Attention")

        cos, sin = position_embeddings
        cos_fp32 = cos.to(torch.float32)
        sin_fp32 = sin.to(torch.float32)
        query_states_fp32, key_states_fp32 = apply_rotary_pos_emb(query_states_fp32, key_states_fp32, cos = cos_fp32, sin = sin_fp32)
        """
        (
            query_states_fp32,
            key_states_fp32,
            value_states_fp32,
            cos_fp32,
            sin_fp32,
            attn_mask_for_sdpa,
        ) = _gemma3_prepare_through_norms(
            self, apply_rotary_pos_emb, query_states_fp16, key_states_fp16, value_states_fp16,
            query_hidden_shape, kv_hidden_shape, position_embeddings, attention_mask, forced_float32 = False,
        ) if _gemma3_use_norm_modules(self, query_states_fp16, key_states_fp16) else prepare(
            hidden_states,
            query_states_fp16,
            key_states_fp16,
            value_states_fp16,
            query_hidden_shape,
            kv_hidden_shape,
            position_embeddings,
            attention_mask,
            self.q_norm,
            self.k_norm,
        )

        if past_key_value is not None:
            cache_kwargs = {
                "sin": sin_fp32, "cos": cos_fp32, "cache_position": cache_position
            }
            if hasattr(self, "sliding_window") and self.sliding_window is not None:
                 cache_kwargs["sliding_window"] = self.sliding_window
            key_states_fp32, value_states_fp32 = past_key_value.update(
                key_states_fp32, value_states_fp32, self.layer_idx, cache_kwargs
            )

        """ ####### REPLACED WITH TORCH_COMPILED_MODULE
        attn_mask_for_sdpa = attention_mask
        if attn_mask_for_sdpa is not None and attn_mask_for_sdpa.dtype != torch.bool:
            attn_mask_for_sdpa = attn_mask_for_sdpa.to(torch.float32)
        """
        attn_impl = getattr(self.config, "_attn_implementation", "sdpa")
        if _UNSLOTH_FLEX_ATTENTION_DISABLED:
            attn_impl = "sdpa"
        if attn_impl == "flex_attention":
            attention_interface = ALL_ATTENTION_FUNCTIONS[attn_impl]
            attn_output_fp32, attn_weights = attention_interface(
                self,
                query_states_fp32,
                key_states_fp32,
                value_states_fp32,
                attn_mask_for_sdpa,
                dropout = self.attention_dropout if self.training else 0.0,
                scaling = getattr(self, "scaling", None),
                sliding_window = getattr(self, "sliding_window", None),
                **kwargs,
            )
        elif (
            past_key_value is None and getattr(self, "is_causal", True)
            and has_packed_documents(kwargs.get("packed_seq_lengths"), bsz)
        ):
            # attention_mask, not its per layer cast: the packed mask check is cached on the tensor.
            attn_output_fp32 = packed_sdpa(
                query_states_fp32, key_states_fp32, value_states_fp32, attention_mask, kwargs["packed_seq_lengths"],
                getattr(self, "sliding_window", None), self.attention_dropout if self.training else 0.0,
                getattr(self, "scaling", None), getattr(self, "num_key_value_groups", 1) or 1,
            )
            attn_weights = None
        else:
            attn_mask_for_sdpa = _prepare_gemma3_sdpa_attention_mask(
                attn_mask_for_sdpa,
                query_states_fp32,
                key_states_fp32,
                getattr(self, "sliding_window", None),
            )
            is_causal = query_states_fp32.shape[2] > 1 and attn_mask_for_sdpa is None and getattr(self, "is_causal", True)
            # During jit tracing shapes are tensors, so is_causal may be a tensor; SDPA needs a bool.
            if torch_jit_is_tracing() and isinstance(is_causal, torch.Tensor): is_causal = is_causal.item()
            attn_output_fp32 = gqa_sdpa(
                query_states_fp32.contiguous(),
                key_states_fp32.contiguous(),
                value_states_fp32.contiguous(),
                attn_mask_for_sdpa,
                self.attention_dropout if self.training else 0.0,
                is_causal,
                getattr(self, "scaling", None),
                getattr(self, "num_key_value_groups", 1) or 1,
            )
            attn_weights = None

        # SDPA returns (bsz, heads, q_len, head_dim); flex_attention returns (bsz, q_len, heads, head_dim).
        if attn_impl != "flex_attention":
            attn_output_fp32 = attn_output_fp32.transpose(1, 2).contiguous()

        attn_output_fp32 = attn_output_fp32.reshape(bsz, q_len, -1)

        attn_output_fp16 = attn_output_fp32

        attn_output_projected = self.o_proj(attn_output_fp16)

        return attn_output_projected, attn_weights
    pass

    has_cache_position = "cache_position" in inspect.signature(
        transformers.models.gemma3.modeling_gemma3.Gemma3Attention.forward
    ).parameters
    functions = _make_gemma3_attn_forwards(forward_function, has_cache_position)
    patch_function_past_key_values(transformers.models.gemma3.modeling_gemma3.Gemma3Attention, "forward", functions, match_level="relaxed")
pass
TEMPORARY_PATCHES.append(patch_Gemma3Attention_generic)
