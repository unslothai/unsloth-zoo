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

__all__ = [
    "INKLING2_MIN_VLLM",
    "is_inkling2_config",
    "inkling2_vllm_refusal",
    "inkling2_engine_args",
    "get_inkling2_vllm_state_dict",
    "convert_inkling2_vllm_to_huggingface",
    "remap_inkling2_lora_keys",
]

import contextlib
import os
import re
from collections import OrderedDict
import torch

INKLING2_MODEL_TYPES = ("inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text")
INKLING2_MIN_VLLM = (0, 35)

# transformers attention leaves -> the names vLLM's native LoRA expects (its hf_to_vllm_mapper).
_LORA_LEAVES = {
    "q_proj.linear": "wq_du",
    "relative_position_bias.linear": "wr_du",
    "o_proj.gate_proj": "gate_attn",
    "sink_proj": "attn_sink_proj",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "o_proj.linear": "wo_ud",
}
# qkvr row order (vllm/models/inkling2/nvidia/attention.py split_sizes): transformers names of each slice.
_QKVR_SLICES = (
    "self_attn.q_proj.linear.weight",
    "self_attn.relative_position_bias.linear.weight",
    "self_attn.o_proj.gate_proj.weight",
    "self_attn.sink_proj.weight",
    "self_attn.k_proj.linear.weight",
    "self_attn.v_proj.linear.weight",
)
_CONTROLLERS = {"attn": "q_message_gate", "k": "k_message_gate", "v": "v_message_gate", "mlp": "mlp_message_gate"}
_CONTROLLER_LEAVES = {
    "down_weight": "down_proj.weight",
    "gain_weight": "message_gate_proj.weight",
    "forget_weight": "forget_gate_proj.weight",
}


def _text_config(config):
    return getattr(config, "text_config", None) or config
pass


def is_inkling2_config(config):
    if config is None: return False
    return getattr(config, "model_type", None) in INKLING2_MODEL_TYPES or \
        getattr(_text_config(config), "model_type", None) in INKLING2_MODEL_TYPES
pass


def _vllm_version():
    try:
        import vllm
        return getattr(vllm, "__version__", None)
    except Exception:
        return None
pass


def _vllm_has_native_inkling2():
    try:
        import importlib.util
        return importlib.util.find_spec("vllm.models.inkling2") is not None
    except Exception:
        return False
pass


def inkling2_vllm_refusal(config, load_in_4bit = False, load_in_8bit = False, vllm_version = None, has_native = None):
    if not is_inkling2_config(config): return None
    version = _vllm_version() if vllm_version is None else vllm_version
    release = None
    if version is not None:
        try:
            from packaging.version import Version
            release = Version(str(version)).release
        except Exception:
            release = None
    if release is None or tuple(release[:2]) < INKLING2_MIN_VLLM:
        return (
            f"Inkling 2 needs vLLM >= 0.35 (its native Inkling 2 model), but vLLM {version} is installed. "
            "Upgrade vLLM to 0.35 or newer, or set fast_inference = False"
        )
    if not (_vllm_has_native_inkling2() if has_native is None else has_native):
        return f"vLLM {version} has no vllm.models.inkling2 (its native Inkling 2 model). Set fast_inference = False"
    if load_in_4bit or load_in_8bit:
        return (
            "vLLM runs Inkling 2 with its own NVFP4 / MXFP8 experts and has no bitsandbytes path for it, so a "
            "bitsandbytes training model could not share its weights. Load with load_in_4bit = False"
        )
    text = _text_config(config)
    loop = getattr(text, "loop_config", None)
    if isinstance(loop, dict) and loop.get("is_varloop", False):
        return "variable-loop Inkling 2 checkpoints (loop_config.is_varloop) are not supported"
    return None
pass


def inkling2_engine_args(config, is_vision_model = False):
    """Text-only engine args; clears the loop serving overrides, which vLLM 0.35 refuses on a fixed-loop checkpoint."""
    args = {"limit_mm_per_prompt": {"image": 0, "video": 0}}
    text = _text_config(config)
    if getattr(text, "loop_config", None) is not None:
        overrides = {"loop_num_passes": None, "loop_share_cache": False}
        args["hf_overrides"] = {"text_config": overrides} if getattr(config, "text_config", None) is not None \
            else overrides
    return args
pass


# vLLM 0.35 caps torch's allocator splitting at 21 MB while it loads the weights and runs profile_run, so a freed
# multi-GiB MoE workspace stays releasable. On Inkling 2 that cap makes each temporary above 21 MB take its own
# segment: reserved memory grows by several MB per batched token and the startup peak can pass the requested
# budget several times over. 512 MB still keeps the multi-GiB blocks unsplit, so they stay releasable.
INKLING2_PROFILE_MAX_SPLIT_MB = 512


@contextlib.contextmanager
def inkling2_profile_split_scope(config):
    """Raise vLLM's startup allocator split cap to INKLING2_PROFILE_MAX_SPLIT_MB for an Inkling 2 engine.

    Only touches vLLM's module default while the engine starts (in-process engines read it in load_model and
    profile_run), never a smaller user value, and restores it on exit. UNSLOTH_INKLING2_PROFILE_SPLIT=0 skips it.
    """
    gpu_worker = None
    old = None
    if is_inkling2_config(config) and os.environ.get("UNSLOTH_INKLING2_PROFILE_SPLIT", "1") != "0":
        try:
            from vllm.v1.worker import gpu_worker
            old = getattr(gpu_worker, "_MAX_SPLIT_SIZE_MB", None)
        except Exception:
            gpu_worker = None
    if not isinstance(old, int) or old >= INKLING2_PROFILE_MAX_SPLIT_MB:
        yield
        return
    gpu_worker._MAX_SPLIT_SIZE_MB = INKLING2_PROFILE_MAX_SPLIT_MB
    try:
        yield
    finally:
        gpu_worker._MAX_SPLIT_SIZE_MB = old
pass


def _refuse(message):
    raise NotImplementedError(f"Unsloth: fast_inference = True cannot share Inkling 2 with vLLM: {message}. "
                              "Set fast_inference = False.")
pass


def _base(module):
    return getattr(module, "base_layer", module)
pass


def _weight(module):
    weight = getattr(_base(module), "weight", None) if module is not None else None
    return weight.data if isinstance(weight, torch.Tensor) else None
pass


def _vllm_language_model(vllm_internals):
    model = getattr(vllm_internals, "model", None)
    if model is None or not hasattr(model, "layers") or getattr(vllm_internals, "lm_head", None) is None:
        _refuse(f"vLLM's {type(vllm_internals).__name__} is not vLLM's native Inkling 2 (no model.layers / lm_head)")
    return model
pass


def get_inkling2_vllm_state_dict(vllm_internals, config):
    """transformers-name views of vLLM's Inkling 2 tensors, relative to the text model (plus lm_head.weight)."""
    text_config = _text_config(config)
    model = _vllm_language_model(vllm_internals)
    vocab = int(getattr(text_config, "unpadded_vocab_size", None) or text_config.vocab_size)
    views = OrderedDict()

    def put(name, tensor):
        if isinstance(tensor, torch.Tensor):
            views[name] = tensor.data if isinstance(tensor, torch.nn.Parameter) else tensor

    put("embed_tokens.weight", _weight(model.embed_tokens))  # padded rows; lm_head is cut to the unpadded vocab below
    for name, norm in (("embed_tokens.embed_norm.weight", "embed_norm"), ("norm.weight", "norm")):
        weight = getattr(getattr(model, norm, None), "weight", None)
        if isinstance(weight, torch.Tensor) and weight.dim() == 2 and weight.shape[0] == 1:
            put(name, weight.data[0])
    lm_head = _weight(vllm_internals.lm_head)
    if lm_head is not None: put("lm_head.weight", lm_head[:vocab])
    if getattr(model, "start_layer", 0) != 0 or getattr(model, "end_layer", len(model.layers)) != len(model.layers):
        _refuse("vLLM split the layers across pipeline stages")

    for kk, layer in enumerate(model.layers):
        p = f"layers.{kk}"
        attn = getattr(layer, "attn", None)
        if attn is None: _refuse(f"vLLM layer {kk} is a {type(layer).__name__} without attn")
        qkvr = _weight(getattr(attn, "qkvr", None))
        sizes = list(getattr(attn, "split_sizes", None) or [])
        if qkvr is None or len(sizes) < 6 or sum(sizes) != qkvr.shape[0]:
            _refuse(f"layer {kk} qkvr has rows {None if qkvr is None else qkvr.shape[0]} for splits {sizes}")
        start = 0
        for name, size in zip(_QKVR_SLICES, sizes[:6]):
            put(f"{p}.{name}", qkvr[start : start + size])
            start += size
        put(f"{p}.self_attn.o_proj.linear.weight", _weight(getattr(attn, "wo_ud", None)))
        put(f"{p}.self_attn.relative_position_bias.proj", getattr(attn, "rel_logits_proj", None))
        put(f"{p}.self_attn.q_proj.norm.scale", getattr(attn, "q_scale", None))
        put(f"{p}.self_attn.relative_position_bias.norm.scale", getattr(attn, "r_scale", None))
        for proj, conv_name in (("k_proj", "k_sconv"), ("v_proj", "v_sconv")):
            conv = getattr(attn, conv_name, None)
            if conv is None: continue
            put(f"{p}.self_attn.{proj}.sconv.conv1d.weight", getattr(conv, "weight", None))
            put(f"{p}.self_attn.{proj}.sconv.static_weight", getattr(conv, "static_w", None))
            put(f"{p}.self_attn.{proj}.sconv.weight_proj.weight", getattr(conv, "weight_proj", None))
        for hf_name, conv_name in (("post_attention_convolution", "attn_sconv"), ("post_mlp_convolution", "mlp_sconv")):
            put(f"{p}.{hf_name}.conv1d.weight", getattr(getattr(layer, conv_name, None), "weight", None))
        attn_norm = getattr(getattr(layer, "attn_norm", None), "weight", None)
        if isinstance(attn_norm, torch.Tensor) and attn_norm.dim() == 2:
            names = ("input_layernorm",) if attn_norm.shape[0] == 1 else \
                ("q_input_layernorm", "k_input_layernorm", "v_input_layernorm")
            for row, name in enumerate(names[:attn_norm.shape[0]]):
                put(f"{p}.{name}.weight", attn_norm.data[row])
        mlp_norm = getattr(getattr(layer, "mlp_norm", None), "weight", None)
        if isinstance(mlp_norm, torch.Tensor) and mlp_norm.dim() == 2:
            put(f"{p}.post_attention_layernorm.weight", mlp_norm.data[0])
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        put(f"{p}.mlp.gate.weight", getattr(gate, "weight", None))
        put(f"{p}.mlp.gate.e_score_correction_bias", getattr(gate, "bias", None))
        controllers = getattr(layer, "controllers", None)
        if controllers is not None:
            for vllm_name, hf_name in _CONTROLLERS.items():
                controller = getattr(controllers, vllm_name, None) if not isinstance(controllers, dict) \
                    else controllers.get(vllm_name, None)
                for leaf, hf_leaf in _CONTROLLER_LEAVES.items():
                    put(f"{p}.{hf_name}.{hf_leaf}", getattr(controller, leaf, None))
    pass
    return views
pass


def _text_model(model):
    inner = getattr(model, "model", None)
    text = getattr(inner, "language_model", None)
    if text is not None: return "model.language_model."
    if inner is not None and hasattr(inner, "layers"): return "model."
    _refuse(f"{type(model).__name__} has no Inkling 2 text model")
pass


def _hf_model_class(config, is_vision_model):
    """transformers' own class by architecture: importing vLLM makes AutoConfig resolve Inkling 2 to vLLM's config."""
    import transformers
    for arch in getattr(config, "architectures", None) or []:
        model_class = getattr(transformers, arch, None)
        if model_class is not None:
            return model_class
    _refuse(f"transformers {transformers.__version__} has no class for {getattr(config, 'architectures', None)}")
pass


def _hf_config(model_class, model_name):
    """The checkpoint's config without the release's ModelOpt marker (a plain load drops it too)."""
    config = model_class.config_class.from_pretrained(model_name)
    try:
        from unsloth.models.inkling2 import drop_inkling2_quantization_config
        drop_inkling2_quantization_config(config, verbose = False)
    except Exception:
        pass
    return config
pass


def _register_expert_dequantization():
    # transformers dequantizes inkling2_loop's released experts itself; Unsloth registers the same for inkling2.
    try:
        from unsloth.models.inkling2 import register_inkling2_expert_dequantization
        register_inkling2_expert_dequantization()
    except Exception:
        pass
pass


def _set_param(model, name, tensor):
    owner_name, _, leaf = name.rpartition(".")
    owner = model.get_submodule(owner_name) if owner_name else model
    if leaf in owner._parameters:
        owner._parameters[leaf] = torch.nn.Parameter(tensor, requires_grad = False)
    else:
        owner._buffers[leaf] = tensor
pass


def convert_inkling2_vllm_to_huggingface(quant_state_dict, config, dtype = torch.bfloat16, is_vision_model = True,
                                         model_name = None, device = None):
    # Leave inference mode: the training copies are saved for backward, which inference tensors cannot be.
    with torch.inference_mode(False), torch.no_grad():
        return _convert_inkling2_vllm_to_huggingface(
            quant_state_dict, config, dtype, is_vision_model, model_name, device,
        )
pass


def _convert_inkling2_vllm_to_huggingface(quant_state_dict, config, dtype, is_vision_model, model_name, device):
    """transformers' Inkling 2 from the checkpoint, with each tensor vLLM holds identically replaced by a view of its storage."""
    model_name = model_name or getattr(config, "model_name", None) or getattr(config, "_name_or_path", None)
    if not model_name: _refuse("the checkpoint path is unknown (config.model_name / _name_or_path unset)")
    views = quant_state_dict
    if device is None:
        device = next(iter(views.values())).device if len(views) else torch.device("cuda")
    _register_expert_dequantization()
    model_class = _hf_model_class(config, is_vision_model)
    model = model_class.from_pretrained(
        model_name, config = _hf_config(model_class, model_name), dtype = dtype, device_map = {"": "cpu"},
    )
    prefix = _text_model(model)
    shared, shared_bytes, copied, copied_bytes, kept = [], 0, [], 0, {}
    tensors = dict(model.named_parameters())
    tensors.update(dict(model.named_buffers()))
    for name, tensor in tensors.items():
        key = name[len(prefix):] if name.startswith(prefix) else name
        view = views.get(key, None)
        reason = None
        if view is None:
            reason = "not in vLLM's layout"
        elif tuple(view.shape) != tuple(tensor.shape):
            reason = f"vLLM shape {tuple(view.shape)}"
        elif view.dtype != tensor.dtype:
            reason = f"vLLM dtype {view.dtype}"
        elif not torch.equal(view.cpu(), tensor):
            _refuse(f"{name} differs between vLLM and the checkpoint transformers loaded (same shape and dtype)")
        if reason is None:
            _set_param(model, name, view)
            shared.append(name)
            shared_bytes += view.numel() * view.element_size()
        else:
            _set_param(model, name, tensor.to(device))
            copied.append(name)
            copied_bytes += tensor.numel() * tensor.element_size()
            kept.setdefault(reason, 0)
            kept[reason] += 1
    pass
    if len(shared) == 0: _refuse("no tensor of vLLM's model matches the training model")
    model.eval()
    model._unsloth_vllm_dtype = dtype
    model._unsloth_vllm_shared_norms = True  # norms are vLLM views: a float32 copy would stop sharing them
    model._unsloth_vllm_nvfp4_layers = 0
    model._unsloth_inkling2_vllm_sharing = {
        "shared": shared, "shared_bytes": shared_bytes, "copied": copied, "copied_bytes": copied_bytes,
        "kept_reasons": kept,
    }
    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        print(f"Unsloth: Inkling 2 shares {len(shared)} tensors ({shared_bytes / 2**20:.1f} MB) with vLLM; "
              f"{len(copied)} stay training copies ({copied_bytes / 2**20:.1f} MB): {kept}")
    return model
pass


_LORA_KEY = re.compile(r"^(?P<head>.*?)(?P<text>(?:model\.language_model\.|model\.))layers\.(?P<layer>\d+)\."
                       r"(?P<leaf>.+?)\.(?P<ab>lora_[AB]|lora_embedding_[AB])(?P<tail>(?:\.[^.]+)*\.weight|)$")


def remap_inkling2_lora_keys(state_dict):
    """Rename adapter keys to vLLM's checkpoint names; refuse non-attention adapters (vLLM expert LoRA needs BF16)."""
    out, refused = {}, []
    for key, value in state_dict.items():
        match = _LORA_KEY.match(key)
        leaf = match.group("leaf") if match is not None else None
        if leaf is not None and leaf.startswith("self_attn.") and leaf[len("self_attn."):] in _LORA_LEAVES:
            new_leaf = _LORA_LEAVES[leaf[len("self_attn."):]]
            new = f"{match.group('head')}model.llm.layers.{match.group('layer')}.attn.{new_leaf}." \
                  f"{match.group('ab')}{match.group('tail')}"
            out[new] = value
        elif ".lora_" in key:
            refused.append(key)
        else:
            out[key] = value
    if refused:
        raise NotImplementedError(
            f"Unsloth: fast_inference = True serves Inkling 2 LoRA through vLLM's native Inkling 2 LoRA, which "
            f"covers the attention projections (q_proj, k_proj, v_proj, o_proj and its gate, sink_proj, "
            f"relative_position_bias.linear) only. {len(refused)} adapter tensors target other modules, e.g. "
            f"'{sorted(refused)[0]}': vLLM keeps the routed experts in NVFP4 / MXFP8 and serves expert LoRA only "
            "on BF16 experts, so rollouts would ignore them.\n"
            "Use target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj'], or fast_inference = False."
        )
    return out
pass
