# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

# merge_and_overwrite_lora and merge_and_dequantize_lora were listed here after they had
# already moved to saving_utils, which made `from unsloth_zoo.peft_utils import *` raise
# AttributeError rather than import anything.
__all__ = [
    "get_peft_regex",
    "exclude_token_selectors",
    "SKIP_QUANTIZATION_MODULES",
    "MOE_ROUTER_MODULES",
    "get_lora_layer_modules",
    "requires_grad_for_gradient_checkpointing",
    "adapter_layout_kwargs",
    "report_unplaced_adapter_tensors",
]

import contextlib
import copy
import inspect
import torch
import os
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Type, TypeVar, Union
from collections import OrderedDict
import re
from .log import logger
from .empty_model import _get_module_attribute

# MoE router leaf names, kept out of auto LoRA targets; `gate` decided by position, not name.
MOE_ROUTER_MODULES = frozenset((
    "router",
))

SHARED_EXPERT_GATE_MODULES = frozenset((
    "shared_expert_gate",
))


# Qwen4Exp's PLE key_proj / value_proj and hyper_connection_mixer carry no attention / mlp tag on a text-only load: named branches.
# Qwen4-35B-A3B (qwen4_moe) is the same architecture under its own model_type.
QWEN4_EXP_MODEL_TYPES = frozenset(("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"))

# LFM2 ShortConv blocks sit under `conv` (no attention / MLP tag), so their Linears need a named branch.
LFM2_MODEL_TYPES = frozenset(("lfm2", "lfm2_moe"))
LFM2_SHORTCONV_LEAVES = ("in_proj", "out_proj")

# Expert leaf names the caller maps onto fused expert parameters (target_parameters) rather than Linear modules.
_EXPERT_LEAF_NAMES = frozenset(("gate_proj", "up_proj", "down_proj", "gate_up_proj", "w1", "w2", "w3"))


def _config_model_types(model):
    """model_type of the config and of every nested sub-config."""
    out, seen = set(), set()
    stack = [getattr(model, "config", None)]
    while stack:
        cfg = stack.pop()
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        out.add(str(getattr(cfg, "model_type", "") or "").lower())
        for value in list(vars(cfg).values()) if hasattr(cfg, "__dict__") else []:
            if hasattr(value, "model_type") and not isinstance(value, (str, int, float, bool)):
                stack.append(value)
    return out


def _moe_router_gate_names(model):
    """`gate` Linears beside `experts` or inside a router module (AfMoE's mlp.router.gate)."""
    modules = dict(model.named_modules())
    names = []
    for name, module in modules.items():
        parent_name, _, leaf = name.rpartition(".")
        if leaf != "gate" or not isinstance(module, torch.nn.Linear):
            continue
        parent = modules.get(parent_name)
        if parent is None:
            continue
        if hasattr(parent, "experts") or "router" in type(parent).__name__.lower():
            names.append(name)
    return names


# nemotron_h_puzzle joins PEFT's Mamba types; its fused kernel bypasses LoRA on out_proj.
MAMBA_MODEL_TYPES = frozenset(("falcon_h1", "mamba", "mamba2", "falcon_mamba", "nemotron_h", "nemotron_h_puzzle"))
MAMBA_ONLY_LEAVES = frozenset(("out_proj", "conv1d"))
# Mamba, Mamba2, Nemotron-H name the mixer `mixer`; Falcon-H1, Bamba, Zamba2 `mamba`.
MAMBA_MIXER_NAMES = ("mixer", "mamba")


def _mamba_scope(model):
    """Return "root" (model is a Mamba family), "nested" (in a sub-config) or None."""
    config = getattr(model, "config", None)
    if config is None:
        return None
    if str(getattr(config, "model_type", "") or "").lower() in MAMBA_MODEL_TYPES:
        return "root"
    seen, stack = set(), [config]
    while stack:
        cfg = stack.pop()
        if id(cfg) in seen or cfg is None:
            continue
        seen.add(id(cfg))
        model_type = str(getattr(cfg, "model_type", "") or "").lower()
        if model_type in MAMBA_MODEL_TYPES:
            return "nested"
        for value in list(vars(cfg).values()) if hasattr(cfg, "__dict__") else []:
            if hasattr(value, "model_type") and not isinstance(value, (str, int, float, bool)):
                stack.append(value)
    return None


TOKEN_SELECTOR_NAME = "indexer"


def token_selector_linears(model):
    """Linears inside a sparse attention indexer, which gets no gradient; DeepSeek V4's outer compressor is not one (it learns)."""
    prefixes, linears = [], []
    for name, module in model.named_modules():
        if not name:
            continue
        if name.rpartition(".")[2] == TOKEN_SELECTOR_NAME or type(module).__name__.endswith("Indexer"):
            prefixes.append(name + ".")
        elif isinstance(module, torch.nn.Linear):
            linears.append(name)
    return [name for name in linears if name.startswith(tuple(prefixes))] if prefixes else []


def _target_selects(target, name, is_regex):
    if is_regex:
        return re.fullmatch(target, name) is not None
    return name == target or name.endswith("." + target)


def _split_token_selectors(model, target_modules):
    selectors = token_selector_linears(model)
    if not selectors or target_modules is None:
        return selectors, []
    is_regex = isinstance(target_modules, str)
    if is_regex and target_modules.lower() == "all-linear":
        return selectors, []
    targets = [target_modules] if is_regex else [str(x) for x in target_modules]
    inside = set(selectors)
    learning_leaves = {
        name.rpartition(".")[2] for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name not in inside
    }
    left_out, asked_for = [], []
    for name in selectors:
        leaf = name.rpartition(".")[2]
        asked = any(
            (TOKEN_SELECTOR_NAME in target or (leaf in target and leaf not in learning_leaves))
            and _target_selects(target, name, is_regex)
            for target in targets
        )
        (asked_for if asked else left_out).append(name)
    return left_out, asked_for


def _report_token_selectors(left_out, asked_for):
    if left_out:
        print(
            f"Unsloth: leaving {len(left_out)} sparse attention indexer projection(s) out of the LoRA targets "
            f"(e.g. {left_out[0]}): the indexer only picks tokens and gets no gradient, so LoRA there would not train."
        )
    if asked_for:
        logger.warning(
            f"Unsloth: target_modules selects {len(asked_for)} sparse attention indexer projection(s) such as "
            f"{asked_for[0]}; the indexer only picks tokens and gets no gradient, so these adapters will not train."
        )


def exclude_token_selectors(model, requested, target_modules, exclude_modules = None):
    """exclude_modules that also drop indexer Linears, for callers not using get_peft_regex. requested = the caller's targets."""
    left_out, asked_for = _split_token_selectors(model, requested)
    if not left_out and not asked_for:
        return exclude_modules
    if target_modules is not None and str(target_modules).lower() != "all-linear":
        is_regex = isinstance(target_modules, str)
        targets = [target_modules] if is_regex else list(target_modules)
        left_out, asked_for = (
            [name for name in names if any(_target_selects(target, name, is_regex) for target in targets)]
            for names in (left_out, asked_for)
        )
    _report_token_selectors(left_out, asked_for)
    if not left_out:
        return exclude_modules
    return merge_excluded_modules(model, left_out, asked_for, exclude_modules)


def _scoped_regex(pattern):
    """pattern as a group, keeping its meaning: global flags must lead, and a verbose '#' comment must not swallow the ')'."""
    def lead_flags(lead_regex):
        lead = re.match(lead_regex, pattern).group()
        return lead, "".join(dict.fromkeys("".join(re.findall(r"\(\?([aiLmsux]+)\)", lead))))
    lead, flags = lead_flags(r"(?:\(\?[aiLmsux]+\)|\s+|#[^\n]*\n?)*")
    if "x" not in flags:
        lead, flags = lead_flags(r"(?:\(\?[aiLmsux]+\))*")
    body = pattern[len(lead):] + ("\n" if "x" in flags else "")
    return f"(?{flags}:{body})" if flags else f"(?:{body})"


def merge_excluded_modules(model, dropped, kept, exclude_modules = None):
    # Layer indices generalised so layers added by layer_replication are excluded too.
    regex = "|".join(sorted({re.sub(r"\\\.\d+(?=\\\.|$)", r"\\.\\d+", re.escape(n)) for n in dropped}))
    if any(re.fullmatch(regex, n) for n in kept):
        regex = "|".join(re.escape(n) for n in dropped)
    if exclude_modules and not isinstance(exclude_modules, str):
        exclude_modules = "|".join(rf"(?:.*\.)?{re.escape(m)}" for m in exclude_modules)
    if exclude_modules:
        try:
            merged = f"(?:{regex}|{_scoped_regex(exclude_modules)})"
            re.compile(merged)
            return merged
        except re.error:
            regex += "".join("|" + re.escape(n) for n, _ in model.named_modules()
                             if n and re.fullmatch(exclude_modules, n))
    return f"(?:{regex})"


def _mamba_only_leaves(model):
    return MAMBA_ONLY_LEAVES if _mamba_scope(model) else frozenset()


def _mamba_subtree_exclusion(leaves):
    return (
        r"(?!.*\.(?:" + "|".join(MAMBA_MIXER_NAMES) + r")\.(?:"
        + "|".join(re.escape(x) for x in sorted(leaves)) + r")$)"
    )


SKIP_QUANTIZATION_MODULES = [
    "lm_head",
    "multi_modal_projector",    # Llama 3.2 Vision, Pixtral, Llava
    "merger",                   # Qwen2 VL
    "modality_projection",      # Idefics, SmolVLM
    "mm_projector",             # Kimi K2.5 / K2.7, LLaVA-style remote code
    "router",                   # MoE Router
    "mlp.gate",                 # MoE Router
    "block_sparse_moe.gate",    # MoE Router
    "moe.gate",                 # MoE Router (Step-3.7 reads its weight directly)
    "shared_expert_gate",
    'mamba',
    "audio_tower",              # Gemma3N audio encoder conformer
    "vision_tower",             # Gemma3 vision encoder (SigLIP)
    "visual",                   # Qwen2/2.5/3-VL, Qwen3.5, GLM-4V vision encoder
    "vision_embedder",          # multimodal embedders kept in full precision
    "embed_vision",
    "embed_audio",
    "score",                    # *ForSequenceClassification head
    "classifier",               # *ForTokenClassification, *ForImageClassification, BERT-family head
    "qa_outputs",               # *ForQuestionAnswering head
]

_LINEAR_FORWARD_RETURNS_TENSOR_CACHE = {}

def _linear_forward_returns_tensor(cls) -> bool:
    """False for an nn.Linear subclass whose forward returns a tuple, which LoRA cannot add to."""
    cached = _LINEAR_FORWARD_RETURNS_TENSOR_CACHE.get(cls)
    if cached is not None:
        return cached
    result = True
    forward = getattr(cls, "forward", None)
    if forward is not None and forward is not torch.nn.Linear.forward:
        try:
            import ast, textwrap
            tree = ast.parse(textwrap.dedent(inspect.getsource(forward)))
            for node in ast.walk(tree):
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
                    result = False
                    break
        except Exception:
            result = True
    _LINEAR_FORWARD_RETURNS_TENSOR_CACHE[cls] = result
    return result
pass


def get_peft_regex(
    model,
    finetune_vision_layers     : bool = True,
    finetune_language_layers   : bool = True,
    finetune_attention_modules : bool = True,
    finetune_mlp_modules       : bool = True,
    target_modules             : List[str] = None,
    vision_tags                : List[str] = ["vision", "image", "visual", "patch",],
    language_tags              : List[str] = ["language", "text",],
    attention_tags             : List[str] = ["self_attn", "attention", "attn", "mixer",],
    mlp_tags                   : List[str] = ["mlp", "feed_forward", "ffn", "dense", "mixer",],
    finetune_audio_layers      : bool = False,
) -> str:
    """
    Create a regex pattern to apply LoRA to only select layers of a model.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    if not finetune_vision_layers and not finetune_language_layers and not finetune_audio_layers:
        raise RuntimeError(
            "Unsloth: No layers to finetune - please select to finetune the vision, language and/or audio layers!"
        )
    if not finetune_attention_modules and not finetune_mlp_modules:
        raise RuntimeError(
            "Unsloth: No modules to finetune - please select to finetune the attention and/or the mlp modules!"
        )
    pass

    from collections import Counter
    modules = model.named_modules()
    linear_modules = [
        name for name, module in modules
        if isinstance(module, torch.nn.Linear) and _linear_forward_returns_tensor(type(module))
    ]

    # Gemma4 ClippableLinear wraps nn.Linear as .linear child -- detect and add those
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4ClippableLinear
        for name, module in model.named_modules():
            if isinstance(module, Gemma4ClippableLinear):
                linear_modules.append(name + ".linear")
    except ImportError:
        pass

    all_linear_modules = Counter(x.rsplit(".")[-1] for x in linear_modules)
    _in_layer_stack = frozenset(
        x.rsplit(".")[-1] for x in linear_modules if re.search(r"\.\d+\.", x)
    )

    # Isolate lm_head / projection matrices (count == 1)
    if target_modules is None:
        only_linear_modules = []
        projection_modules  = {}
        for j, (proj, count) in enumerate(all_linear_modules.items()):
            if proj in MOE_ROUTER_MODULES:
                # Llama 4 and PhiMoE routers return a tuple, which breaks PEFT's LoRA forward (it reads result.dtype), so these routers are skipped.
                continue
            # Seen once = a head (lm_head), unless inside a numbered layer stack (one layer of a kind).
            if count != 1 or proj in _in_layer_stack:
                only_linear_modules.append(proj)
            else:
                projection_modules[proj] = j
    else:
        assert(type(target_modules) is list)
        only_linear_modules = list(target_modules)
    pass

    # Mamba fused kernels read out_proj / conv1d weights directly (LoRA never runs) and PEFT >= 0.17 refuses them.
    mamba_nested_exclusion = None
    if target_modules is None:
        mamba_scope = _mamba_scope(model)
        mamba_leaves = MAMBA_ONLY_LEAVES if mamba_scope else frozenset()
        if mamba_leaves:
            dropped = [x for x in only_linear_modules if x in mamba_leaves]
            if mamba_scope == "root":
                only_linear_modules = [x for x in only_linear_modules if x not in mamba_leaves]
            elif dropped:
                # Only the Mamba subtree: a vision/audio tower's own out_proj stays a target.
                mamba_nested_exclusion = _mamba_subtree_exclusion(mamba_leaves)
            if dropped:
                logger.info(
                    f"Unsloth: leaving {', '.join(dropped)} out of the LoRA targets"
                    + (" of the Mamba mixers" if mamba_scope == "nested" else "")
                    + ": a Mamba mixer feeds them to its fused kernels, so an adapter on them would not train."
                )
    pass

    regex_model_parts = []
    if finetune_vision_layers:     regex_model_parts += vision_tags
    if finetune_language_layers:   regex_model_parts += language_tags
    regex_components  = []
    if finetune_attention_modules: regex_components  += attention_tags
    if finetune_mlp_modules:       regex_components  += mlp_tags

    regex_model_parts = "|".join(regex_model_parts)
    regex_components  = "|".join(regex_components)

    match_linear_modules = r"(?:" + "|".join(re.escape(x) for x in only_linear_modules) + r")"
    # No trailing .*?: fullmatch would let attn.proj_drop (Dropout) match; the dot anchors leaf
    # names.
    if regex_model_parts == "":
        # Audio-only: base matcher would hit every attn/mlp leaf, so only audio branches apply.
        regex_matcher = r"(?!x)x"  # never matches
    else:
        regex_matcher = \
            r".*?(?:"  + regex_model_parts + \
            r").*?(?:" + regex_components + \
            r").*?\."  + match_linear_modules

        # Also account for model.layers.0.self_attn/mlp type modules like Qwen
        if finetune_language_layers:
            # Like the composite branch, so text-only loads reach nested leaves (mlp.shared_expert.up_proj) and
            # linear_attn.* components; routed experts (mlp.experts.<N>.up_proj) stay out, since unsloth widens remote
            # expert blocks itself and keeps native Qwen3-MoE experts (transformers 4.x) off LoRA.
            regex_matcher = r"(?:" + regex_matcher + \
            r")|(?:\bmodel\.layers\.[\d]{1,}(?!.*\.experts\.\d)\..*?(?:" + regex_components + \
            r").*?\.(?:" + match_linear_modules + r"))"
        pass
    pass

    # Gemma 3N/4 audio/vision Linears lack attn/mlp tags: add name-anchored branches, appended only
    # if fullmatch hits a Linear, gated on Gemma model_type so other archs stay byte-identical;
    # scoped to attn/mlp and any explicit target_modules; Mistral3 shares some leaf names.
    def _scoped(leaves):
        if target_modules is not None:
            return [x for x in leaves if x in only_linear_modules]
        return leaves

    _config        = getattr(model, "config", None)
    _model_type    = str(getattr(_config, "model_type", "") or "").lower()
    _architectures = " ".join(getattr(_config, "architectures", None) or []).lower()
    _is_gemma_mm   = (
        "gemma4"  in _model_type or "gemma4"  in _architectures or
        "gemma3n" in _model_type or "gemma3n" in _architectures or
        # EmbeddingGemma 2 carries Gemma 4 vision / audio towers under its own model_type.
        "embedding_gemma2" in _model_type or "embeddinggemma2" in _architectures
    )

    def _linear_aware_branches(cores):
        # Only real nn.Linear cores: optional .linear would double-process the inner Linear.
        out = []
        for core in cores:
            if any(re.fullmatch(r".*?" + core + r"\.linear", name, flags = re.DOTALL) for name in linear_modules):
                out.append(r"(?:.*?" + core + r"\.linear)")
            if any(re.fullmatch(r".*?" + core, name, flags = re.DOTALL) for name in linear_modules):
                out.append(r"(?:.*?" + core + r")")
        return out

    candidate_branches = []
    if finetune_audio_layers and _is_gemma_mm:
        # conv/norm leaves are not nn.Linear so never candidates; conformer attention leaves follow
        # finetune_attention_modules; feed-forward, lightweight-conv, subsample and output projections follow
        # finetune_mlp_modules; a dot before each leaf keeps k_proj from matching relative_k_proj.
        audio_leaves = []
        if finetune_attention_modules:
            audio_leaves += ["q_proj", "k_proj", "v_proj", "relative_k_proj", "pos_proj", "post"]
        if finetune_mlp_modules:
            audio_leaves += ["ffw_layer_1", "ffw_layer_2", "linear_start", "linear_end",
                             "input_proj_linear", "output_proj"]
        audio_leaves = _scoped(audio_leaves)
        audio_cores = [r"\baudio_tower\.(?:.*\.)?" + re.escape(x) for x in audio_leaves]
        # The audio projector is a feed-forward projection -> gate under the mlp flag.
        if finetune_mlp_modules and _scoped(["embedding_projection"]):
            audio_cores.append(r"\bembed_audio\.embedding_projection")
        candidate_branches += _linear_aware_branches(audio_cores)
    # Voxtral (Whisper-style) / Voxtral Realtime (Mistral-style) audio_tower + projector carry no language tag.
    _is_voxtral = _model_type.startswith("voxtral") or "voxtral" in _architectures
    if finetune_audio_layers and _is_voxtral:
        audio_leaves = []
        if finetune_attention_modules:
            audio_leaves += ["q_proj", "k_proj", "v_proj", "out_proj", "o_proj"]
        if finetune_mlp_modules:
            audio_leaves += ["fc1", "fc2", "gate_proj", "up_proj", "down_proj"]
        audio_leaves = _scoped(audio_leaves)
        audio_cores = [r"\baudio_tower\.(?:.*\.)?" + re.escape(x) for x in audio_leaves]
        if finetune_mlp_modules:
            audio_cores += [r"\bmulti_modal_projector\." + re.escape(x)
                            for x in _scoped(["linear_1", "linear_2"])]
        candidate_branches += _linear_aware_branches(audio_cores)
    if finetune_vision_layers and finetune_mlp_modules and _is_gemma_mm:
        # Gemma vision embedders are flat projection and dense Linears, so gate them under the mlp flag like the audio projector; attention-only stays clean.
        vision_cores = []
        # Gemma 4 12B: checkpoints say vision_embedder.patch_dense, transformers loads both Linears under embed_vision.
        if _scoped(["embedding_projection"]): vision_cores.append(r"\bembed_vision\.(?:multimodal_embedder\.)?embedding_projection")
        if _scoped(["patch_dense"]):          vision_cores.append(r"\b(?:vision_embedder|embed_vision)\.patch_dense")
        if _scoped(["input_proj"]):           vision_cores.append(r"\bvision_tower\.patch_embedder\.input_proj")
        candidate_branches += _linear_aware_branches(vision_cores)
    _is_qwen4_exp = bool(_config_model_types(model) & QWEN4_EXP_MODEL_TYPES)
    if _is_qwen4_exp and finetune_language_layers:
        qwen4_cores = []
        if finetune_mlp_modules:
            qwen4_cores += [r"\.ple\." + re.escape(x) for x in _scoped(["key_proj", "value_proj"])]
        qwen4_cores += [r"\bhyper_connection_mixer\." + re.escape(x)
                        for x in _scoped(["input_mix_weight_down", "input_mix_weight_up"])]
        candidate_branches += _linear_aware_branches(qwen4_cores)
    # ShortConv replaces attention on LFM2 conv layers, so it follows the language / attention flags.
    if (_config_model_types(model) & LFM2_MODEL_TYPES) and finetune_language_layers and finetune_attention_modules:
        lfm2_cores = [r"\blayers\.\d+\.conv\." + re.escape(x) for x in _scoped(list(LFM2_SHORTCONV_LEAVES))]
        candidate_branches += _linear_aware_branches(lfm2_cores)
    # DeepSeek-V4.1 engram wkv: no attn/mlp ancestor, so it follows the language/mlp flags.
    _dsv41_engram = [
        name + ".wkv" for name, module in model.named_modules()
        if type(module).__name__ == "DeepseekV41Engram"
    ]
    if _dsv41_engram and finetune_language_layers and finetune_mlp_modules and _scoped(["wkv"]):
        candidate_branches.append(r"(?:.*?\.engram\.wkv)")
    # _linear_aware_branches already emits only real Linear matches; this re-filter is for safety and mirrors PEFT's own re.fullmatch matcher exactly.
    extra_branches = [
        branch for branch in candidate_branches
        if any(re.fullmatch(branch, name, flags = re.DOTALL) for name in linear_modules)
    ]
    if extra_branches:
        regex_matcher = r"(?:" + regex_matcher + r")|" + "|".join(extra_branches)
    pass

    # Fallback for unmatched vision/language part, dropping the part check; never audio-only (pulls
    # in language stack); fullmatch, not re.search (hits CSM's depth_decoder; PEFT rejects).
    if regex_model_parts != "":
        check = any(re.fullmatch(regex_matcher, name, flags = re.DOTALL) for name in linear_modules)
        if not check:
            # A part switched off stays out: GIT's decoder has no language tag, so this would re-add its vision tower.
            disabled_tags = []
            if not finetune_vision_layers:   disabled_tags += vision_tags
            if not finetune_language_layers: disabled_tags += language_tags
            disabled_parts = r"(?!.*(?:" + "|".join(disabled_tags) + r"))" if disabled_tags else ""
            # Frozen audio codecs (CSM / Kyutai Mimi) run under no_grad, so LoRA there never trains.
            regex_matcher = \
                disabled_parts + \
                r"(?!(?:.*\.)?(?:codec_model|audio_tokenizer|acoustic_tokenizer|semantic_tokenizer)\.)" + \
                r".*?(?:" + regex_components + \
                r").*?\." + match_linear_modules
    pass

    # Exclude parameter-free leaves by exact name only (Nemotron-H's Identity fc1_latent_proj is a Linear elsewhere).
    placeholders = [
        name for name, module in model.named_modules()
        if name
        and next(module.parameters(recurse = False), None) is None
        and next(module.children(), None) is None
        and re.fullmatch(regex_matcher, name, flags = re.DOTALL)
    ]
    if placeholders:
        logger.info(
            f"Unsloth: leaving {len(placeholders)} parameter-free placeholder module(s) out of "
            f"the LoRA targets, e.g. {placeholders[0]}"
        )
    # A trained router can overflow (unsloth#3690); only an explicit target_modules trains it.
    router_gates = [] if target_modules is not None else [
        name for name in _moe_router_gate_names(model)
        if re.fullmatch(regex_matcher, name, flags = re.DOTALL)
    ]
    if router_gates:
        logger.info(
            f"Unsloth: leaving {len(router_gates)} MoE router gate(s) out of the LoRA targets, "
            f"e.g. {router_gates[0]}. Add \"gate\" to target_modules to train them."
        )
    left_out, asked_for = _split_token_selectors(model, target_modules)
    # The branches above read a target as a leaf name, so a full path to an indexer layer matches none of them.
    by_path = [name for name in asked_for if re.fullmatch(regex_matcher, name, flags = re.DOTALL) is None]
    if by_path and finetune_language_layers and finetune_attention_modules:
        regex_matcher = r"(?:" + regex_matcher + r")|" + "|".join(re.escape(name) for name in by_path)
    selectors, asked_for = (
        [name for name in names if re.fullmatch(regex_matcher, name, flags = re.DOTALL)]
        for names in (left_out, asked_for)
    )
    _report_token_selectors(selectors, asked_for)
    # Linear(H, 1) gate: a rank-r adapter would dwarf it, so only explicit target_modules trains it.
    shared_expert_gates = [] if target_modules is not None else [
        name for name in linear_modules
        if name.rsplit(".", 1)[-1] in SHARED_EXPERT_GATE_MODULES
        and re.fullmatch(regex_matcher, name, flags = re.DOTALL)
    ]
    if shared_expert_gates:
        logger.info(
            f"Unsloth: leaving {len(shared_expert_gates)} MoE shared expert gate(s) out of the LoRA targets, "
            f"e.g. {shared_expert_gates[0]}. Add \"shared_expert_gate\" to target_modules to train them."
        )
    excluded = placeholders + router_gates + shared_expert_gates + selectors
    if excluded:
        regex_matcher = (
            r"(?!(?:" + "|".join(re.escape(x) for x in excluded) + r")$)(?:" + regex_matcher + r")"
        )
    pass

    check = any(re.search(regex_matcher, name, flags = re.DOTALL) for name in linear_modules)
    if not check and target_modules is not None:
        raise RuntimeError(
            f"Unsloth: No layers to finetune? You most likely specified target_modules = {target_modules} incorrectly!"
        )
    elif not check:
        raise RuntimeError(
            f"Unsloth: No layers to finetune for {model.config._name_or_path}. Please file a bug report!"
        )
    pass
    if mamba_nested_exclusion is not None:
        regex_matcher = mamba_nested_exclusion + r"(?:" + regex_matcher + r")"
    if target_modules is not None:
        _warn_dropped_target_modules(model, target_modules, regex_matcher, linear_modules)
    return regex_matcher
pass


def _warn_dropped_target_modules(model, target_modules, regex_matcher, linear_modules):
    """Warn about requested leaves that select no Linear once the regex is built, instead of dropping them silently."""
    # All Unsloth Zoo code licensed under LGPLv3
    def _names(leaf, names):
        dotted = "." + leaf + "."
        return any(dotted in ("." + name + ".") for name in names)

    matched = [name for name in linear_modules if re.fullmatch(regex_matcher, name, flags = re.DOTALL)]
    other_names = [name for name, _ in model.named_modules()]
    has_experts = any(".experts." in ("." + name + ".") for name in other_names)
    other_names += [name for name, _ in model.named_parameters()]

    left_out, not_found = [], []
    for leaf in dict.fromkeys(str(x) for x in target_modules):
        if _names(leaf, matched):
            continue
        named = [name for name in linear_modules if _names(leaf, [name])]
        if named and all(".experts." in ("." + name + ".") for name in named):
            # Native per-expert Linears (Qwen3-MoE on transformers 4.x, Mixtral): the caller widens to them.
            continue
        if named:
            # The attention / MLP / layer-family filters left every instance out.
            left_out.append(leaf)
        elif (has_experts and leaf in _EXPERT_LEAF_NAMES) or _names(leaf, other_names):
            # Fused experts / non-Linear modules: handled or rejected by the caller.
            continue
        else:
            not_found.append(leaf)
    if not left_out and not not_found:
        return
    config = getattr(model, "config", None)
    arch = str(getattr(config, "model_type", "") or type(model).__name__)
    if left_out:
        logger.warning(
            f"Unsloth: target_modules {left_out} name Linear layers of this {arch} model, but none of them sit under "
            f"a module the finetune_(vision|language|attention|mlp) filters select, so they get no LoRA adapter. "
            f"Pass a regex string or check the finetune_* flags to train them."
        )
    if not_found:
        logger.warning(
            f"Unsloth: target_modules {not_found} match no module in this {arch} model, so they get no LoRA "
            f"adapter. Check the names against model.named_modules()."
        )
pass


def get_lora_layer_modules():
    # All Unsloth Zoo code licensed under LGPLv3
    import peft.tuners.lora
    path = os.path.split(peft.tuners.lora.__file__)[0]
    files = os.listdir(path)

    Linear_LoRA_Layers = []
    for file in files:
        if file == "__init__.py" or not file.endswith(".py"): continue
        item = f"peft.tuners.lora.{file[:-len('.py')]}"
        # Skip submodules whose optional backend (bnb/eetq/awq/...) is missing instead of crashing LoRA-layer discovery.
        try:
            exec(f"import {item}", locals(), globals())
        except (ImportError, OSError, ValueError, AttributeError, TypeError) as exception:
            logger.debug(
                f"Unsloth: Skipping LoRA layers from `{item}` "
                f"(optional backend unavailable): {exception}"
            )
            continue
        modules = dir(eval(item))
        modules = [x for x in modules if x.startswith("Linear") or x.endswith("Linear")]
        if len(modules) == 0: continue
        exec(f"from {item} import ({', '.join(modules)})", locals(), globals())
        Linear_LoRA_Layers += [(eval(x), item, x,) for x in modules]
    pass
    return tuple(Linear_LoRA_Layers)
pass


def _outside_compiled_region(root, embeddings):
    """The input embedding's outermost ancestor below `root` whose class Unsloth's compiler swapped in
    (AST's ASTEmbeddings): a hook there runs outside torch.compile, where requires_grad_() is allowed."""
    path = next((name for name, sub in root.named_modules() if sub is embeddings), None)
    if not path:
        return embeddings
    current = root
    for part in path.split(".")[:-1]:
        current = getattr(current, part)
        if type(current).__module__.startswith("unsloth_compiled_module"):
            return current
    return embeddings
pass


def _frozen_frontend(module):
    """The frozen child whose output starts a tower's checkpointed layer loop, else None.

    Matches `h = self.<child>(<first input>, ...)` ahead of `for layer in self.<ModuleList>:` with
    `layer(h, ...)`, every later assignment to `h` reading `h`. Flipping that output, not the raw
    audio input, keeps autograd out of the frozen front end (Parakeet / Canary conv subsampling): the
    same adapter gradients without its activations and input gradients."""
    import ast, textwrap
    forward = getattr(type(module), "forward", None)
    if forward is None or hasattr(forward, "_torchdynamo_orig_callable"):
        return None
    if type(module).__module__.startswith("unsloth_compiled_module"):
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(forward)))
    except Exception:
        return None
    fn = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if fn is None or len(fn.args.args) < 2:
        return None
    first_input = fn.args.args[1].arg
    # Audio front ends only: a vision patch embedding is one cheap conv, not worth widening the change.
    if first_input not in ("input_features", "input_values", "audio_mel", "audio_values"):
        return None

    def self_attr(node):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            return node.attr
        return None

    loop_index = None
    for i, stmt in enumerate(fn.body):
        if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
            it = stmt.iter
            name = self_attr(it)
            if isinstance(getattr(module, name or "", None), torch.nn.ModuleList):
                loop_index = i
                break
    if loop_index is None:
        return None
    loop = fn.body[loop_index]
    hidden = child = None
    for stmt in fn.body[:loop_index]:
        if (child is None and isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Call)
                and self_attr(stmt.value.func) and stmt.value.args
                and isinstance(stmt.value.args[0], ast.Name) and stmt.value.args[0].id == first_input):
            hidden, child = stmt.targets[0].id, self_attr(stmt.value.func)
            continue
        for node in ast.walk(stmt):
            targets = node.targets if isinstance(node, ast.Assign) else \
                [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else []
            for target in targets:
                stores = {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
                if hidden is None or hidden not in stores:
                    continue
                value = getattr(node, "value", None)
                metadata = {
                    id(n.value) for n in ast.walk(value) if isinstance(n, ast.Attribute)
                    and n.attr in ("shape", "size", "dtype", "device", "ndim")
                } if value is not None else set()
                reads = value is not None and any(
                    isinstance(n, ast.Name) and n.id == hidden and id(n) not in metadata for n in ast.walk(value)
                )
                detaches = value is not None and any(
                    isinstance(n, ast.Attribute) and n.attr in ("detach", "data", "detach_") for n in ast.walk(value)
                )
                if not isinstance(target, ast.Name) or not (reads or isinstance(node, ast.AugAssign)) or detaches:
                    return None
    if child is None:
        return None
    layer = loop.target.id
    feeds = any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == layer
        and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id == hidden
        for n in ast.walk(loop)
    )
    frontend = getattr(module, child, None)
    if not feeds or not isinstance(frontend, torch.nn.Module):
        return None
    params = list(frontend.parameters())
    if not params or any(p.requires_grad for p in params):
        return None
    return frontend
pass


def _freeze_unused_feature_encoders(model):
    """wav2vec2-style feature encoders (`_requires_grad`, `_freeze_parameters`) flag their input as
    requiring grad unless frozen, so a frozen conv stack still runs its whole backward. Mark the ones
    LoRA left frozen as frozen, as `freeze_feature_encoder()` does."""
    for module in model.modules():
        if getattr(module, "_requires_grad", None) is not True or not callable(getattr(module, "_freeze_parameters", None)):
            continue
        params = list(module.parameters())
        if params and not any(p.requires_grad for p in params):
            module._requires_grad = False
pass


def _subsampling_input_to_16bit(module, args, kwargs):
    """Pre-hook for the FastConformer subsampling (Parakeet, Canary): float32 features to 16 bit.

    Unsloth's conv dtype wrapper casts a conv's input to its weight dtype and the result back to the
    input's dtype, so float32 input_features kept the frozen conv stack in float32: twice autocast's
    activation memory. Casting up front is bit identical: every conv already ran in the 16-bit weight
    dtype, the ReLUs and 0/1 masks between them are exact, and autocast feeds the closing 16-bit Linear
    the same values. A quantized closing Linear (QLoRA) computes in its input's dtype, so it is skipped.
    A hook, not a forward patch, so the compiler's view of the forward is unchanged."""
    layers = getattr(module, "layers", None)
    weight = getattr(layers[0], "weight", None) if layers is not None and len(layers) else None
    linear_weight = getattr(getattr(module, "linear", None), "weight", None)
    if not (
        isinstance(weight, torch.Tensor) and weight.dtype in (torch.float16, torch.bfloat16)
        and isinstance(linear_weight, torch.Tensor) and linear_weight.dtype in (torch.float16, torch.bfloat16)
        and not hasattr(linear_weight, "quant_state")
    ):
        return None
    if args and type(args[0]) is torch.Tensor and args[0].dtype == torch.float32:
        return (args[0].to(weight.dtype),) + tuple(args[1:]), kwargs
    features = kwargs.get("input_features")
    if type(features) is torch.Tensor and features.dtype == torch.float32:
        return args, {**kwargs, "input_features": features.to(weight.dtype)}
    return None
pass


def _cast_subsampling_inputs(model):
    for module in model.modules():
        if type(module).__name__ != "ParakeetEncoderSubsamplingConv2D":
            continue
        for key, hook in list(module._forward_pre_hooks.items()):
            if getattr(hook, "__name__", "") == "_subsampling_input_to_16bit":
                del module._forward_pre_hooks[key]
                getattr(module, "_forward_pre_hooks_with_kwargs", {}).pop(key, None)
        module.register_forward_pre_hook(_subsampling_input_to_16bit, with_kwargs = True)
pass


# UNSLOTH_VISION_PIXEL_GRAD=1: the raw pixels carry a gradient through the frozen patch embedding, as before.
_VISION_PIXEL_GRAD = [os.environ.get("UNSLOTH_VISION_PIXEL_GRAD", "0") == "1"]


def _frozen_patch_embeddings(module):
    """Frozen convolutional children of a vision tower ahead of its layers (`patch_embed`, `embeddings`)."""
    found = []
    for child in module.children():
        params = list(child.parameters())
        if not params or any(p.requires_grad for p in params):
            continue
        parts = list(child.modules())
        if any(isinstance(m, torch.nn.ModuleList) for m in parts):
            continue
        if any(isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d)) for m in parts):
            found.append(child)
    return found


def _flag_input(x):
    if not x.requires_grad:
        x.requires_grad_(True)
        x._unsloth_flagged_input = True


def _patch_embedding_hook(module, args, kwargs, output):
    # The pre-hook on the tower flags the raw pixels so that its checkpointed layers get gradients. Autograd then also
    # computes the gradient of those pixels: one convolution backward that nobody reads (72 ms of a 615 ms step,
    # Qwen3-VL-2B on an RTX 4060 Ti). Start the graph at the output of the frozen embedding instead.
    if torch.compiler.is_compiling() or _VISION_PIXEL_GRAD[0] or not torch.is_grad_enabled():
        return None
    # Only behind an input flagged here: one from trainable layers, or flagged by the caller, keeps its graph.
    inputs = [x for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor) and x.requires_grad]
    if not all(getattr(x, "_unsloth_flagged_input", False) for x in inputs) or any(p.requires_grad for p in module.parameters()):
        return None

    def restart(x):
        # A clone, since a tower may add its position embeddings to a leaf in place.
        return x.detach().requires_grad_(True).clone() if type(x) is torch.Tensor and x.requires_grad else x

    if type(output) in (tuple, list):
        return type(output)(restart(x) for x in output)
    return restart(output)


def requires_grad_for_gradient_checkpointing(model):
    # All Unsloth Zoo code licensed under LGPLv3
    # Enables requires_grad to make gradient checkpointing work on
    # non language models that don't just use .embed_tokens
    def register_other_hooks(name1, name2, module, _hooks):
        # Delete in place: kept hooks keep their ids, flags and RemovableHandles.
        hooks = getattr(module, _hooks)
        for key, value in list(hooks.items()):
            qualname = getattr(value, "__qualname__", "")
            if name1 in qualname or name2 in qualname or name2 in getattr(value, "__name__", ""):
                del hooks[key]
                for flags in (f"{_hooks}_with_kwargs", f"{_hooks}_always_called"):
                    getattr(module, flags, {}).pop(key, None)
    pass

    # Remove all previous forward hooks for gradient checkpointing
    for name, module in model.named_modules():
        if len(module._forward_hooks) != 0:
            register_other_hooks(
                "enable_input_require_grads",
                "make_inputs_require_grad",
                module,
                "_forward_hooks",
            )
        pass
    pass

    def requires_grad_post_hook(module, input, output):
        type_output = type(output)
        if type_output is torch.Tensor:
            target = output
        else:
            try: # For HF dataclass, try loss or logits
                if hasattr(output, "loss") and output.loss is not None:
                    target = output.loss
                elif hasattr(output, "logits") and output.logits is not None: # RL like GRPO has no loss (no labels)
                    target = output.logits
                elif hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
                    # Encoder / decoder-style embedding backbones (e.g. Qwen3-Embedding) return a
                    # BaseModelOutputWithPast with only last_hidden_state (no loss/logits) when called
                    # for sentence embeddings. Make it require grad so gradient checkpointing works.
                    # See https://github.com/unslothai/unsloth/issues/5360
                    target = output.last_hidden_state
                else:
                    # Raise while tracing too: is_compiling() is constant folded, so a skip
                    # here is permanent and the region trains with no adapter gradients.
                    raise ValueError("Neither loss, logits, nor last_hidden_state are available for grad post hook.")
            except Exception as e:
                raise RuntimeError(f"Unsloth: Failed to make output require gradients: {e}")
        # Dynamo rejects requires_grad_() only when it would flip the flag, so skipping the
        # no-op keeps fullgraph = True working. Skipping a real flip would break the frozen
        # input embedding this also lands on, losing every checkpointing gradient. Without
        # grad (a compiled decode step) nothing is recorded, so the flip is moot there.
        if torch.compiler.is_compiling() and (target.requires_grad or not torch.is_grad_enabled()): return
        target.requires_grad_(True)
    pass

    def requires_grad_post_hook_eager(module, input, output):
        # Skipped when compiling: requires_grad flip is a graph break in Gemma 3N's embedder.
        if torch.compiler.is_compiling(): return
        requires_grad_post_hook(module, input, output)
    pass

    def requires_grad_pre_hook(module, args, kwargs):
        # Dynamo cannot trace requires_grad_(), and Gemma 3N compiles a LoRA target
        # (embed_audio.embedding_projection) with fullgraph = True, so it is a hard error.
        # Safe to skip: anything traced here is already downstream of trainable LoRA weights.
        if torch.compiler.is_compiling(): return
        # Try positional args first (normal text models)
        if args:
            first = args[0]
            if type(first) is torch.Tensor:
                if torch.is_floating_point(first):
                    _flag_input(first)
                return
            pass
        pass
        # Kwargs-only path (VLMs like Idefics3, SmolVLM2, Llava, Qwen2VL, etc.):
        # inputs_embeds is universal; hidden_states covers vision encoders;
        # pixel_values covers image inputs.
        for key in ("inputs_embeds", "hidden_states", "pixel_values"):
            tensor = kwargs.get(key)
            if tensor is not None and type(tensor) is torch.Tensor:
                if torch.is_floating_point(tensor):
                    _flag_input(tensor)
                return
            pass
        pass
        # Fallback: scan kwargs for any float tensor
        for key, val in kwargs.items():
            if type(val) is torch.Tensor and torch.is_floating_point(val):
                _flag_input(val)
                return
            pass
    pass

    def requires_grad_frontend_hook(module, input, output):
        if torch.compiler.is_compiling(): return
        target = output
        if type(target) in (tuple, list):
            target = next((x for x in target if type(x) is torch.Tensor), None)
        if type(target) is torch.Tensor and torch.is_floating_point(target) and torch.is_grad_enabled():
            target.requires_grad_(True)
    pass

    def collect_hook_targets():
        hook_targets = OrderedDict()
        fallback_targets = OrderedDict()
        # Maps id(forward) to (forward, source); holding forward stops its id being reused.
        forward_sources = {}

        for name, param in model.named_parameters():
            if not param.requires_grad: continue

            name = re.sub(r"\.([\d]{1,})\.", r"[\1].", name)
            name_components = name.split(".")

            if len(name_components) == 0:
                raise RuntimeError("Unsloth: Model has 0 layers?")

            final_where = None
            fallback_name = None
            fallback_module = None

            for j in range(len(name_components)-1, 0, -1):
                name_curr = name_components[j]
                name_pre  = "model." + ".".join(name_components[:j])
                # Disable [\d] since it fails in gradient checkpointing
                if re.search(r"\[[\d]{1,}\]", name_pre): continue
                module = _get_module_attribute(model, ".".join(name_components[:j]))
                fallback_name   = name_pre
                fallback_module = module
                if hasattr(module, "forward"):
                    forward_function = module.forward
                    forward_function = getattr(forward_function, "__func__", forward_function)
                    cached = forward_sources.get(id(forward_function))
                    if cached is None:
                        try: source = inspect.getsource(module.forward)
                        except: source = None
                        # Compiled classes keep the layer loop in `<Class>_forward`; accelerate wraps forward again.
                        try:
                            function = inspect.unwrap(module.forward)
                            compiled = function.__globals__[function.__qualname__.replace(".", "_")]
                            source = (source or "") + inspect.getsource(compiled)
                        except: pass
                        cached = forward_sources[id(forward_function)] = (forward_function, source)
                    forward = cached[1]
                    if forward is None: continue

                    if f"self.{name_curr}(" in forward:
                        final_where = j + 1
                        break

                    # Fix self.blocks[0] like in Qwen
                    module_list = re.sub(r"\[[\d]{1,}\]", "", name_curr)
                    if f"in self.{module_list}:" in forward:
                        final_where = j
                        break
                    elif re.search(r"for [^\s]{3,} in self\." + module_list, forward) is not None:
                        # Might have failed finding self.layers: like self.layers[...]:
                        final_where = j
                        break
                    elif re.search(r"for [^\n:]+ in enumerate\(self\." + module_list + r"\b", forward) is not None:
                        final_where = j
                        break
                    pass
                pass
            pass

            if final_where is None:
                if fallback_module is not None:
                    fallback_targets[fallback_name] = fallback_module
                continue
            pass

            module_name = "model." + ".".join(name_components[:final_where])
            module = _get_module_attribute(model, ".".join(name_components[:final_where]))
            hook_targets[module_name] = module
        pass
        return hook_targets, fallback_targets
    pass

    _freeze_unused_feature_encoders(model)
    _cast_subsampling_inputs(model)
    hook_targets, fallback_targets = collect_hook_targets()
    if len(hook_targets) == 0 and len(fallback_targets) == 0: return

    hook_target_ids = {id(module) for module in hook_targets.values()}
    for fallback_name, fallback_target in fallback_targets.items():
        if id(fallback_target) in hook_target_ids: continue
        logger.info(
            f"Unsloth: Falling back to output gradient hook for `{fallback_name}` "
            f"during gradient checkpointing."
        )
        register_other_hooks(
            "requires_grad_post_hook",
            "requires_grad_post_hook",
            fallback_target,
            "_forward_hooks",
        )
        fallback_target.register_forward_hook(requires_grad_post_hook)
    pass
    if len(hook_targets) == 0: return

    for module_name, module in hook_targets.items():
        logger.info(f"Unsloth: Making `{module_name}` require gradients")

        still_need_patching = True
        if hasattr(module, "get_input_embeddings"):
            embeddings = None
            try:
                embeddings = module.get_input_embeddings()
            except NotImplementedError:
                logger.info(
                    f"Unsloth: `{module_name}` has no input embeddings; using a pre-forward hook."
                )
            except Exception as exception:
                logger.warning(
                    f"Unsloth: Failed to register input-embedding hook for `{module_name}`: {exception}. "
                    "Falling back to pre-forward hook."
                )
            else:
                # Keep `module` on the tower: the fallback below hooks it.
                if embeddings is not None:
                    embeddings = _outside_compiled_region(module, embeddings)
                try:
                    register_other_hooks(
                        "requires_grad_post_hook",
                        "requires_grad_post_hook",
                        embeddings,
                        "_forward_hooks",
                    )
                    embeddings.register_forward_hook(requires_grad_post_hook)
                    logger.info(f"Unsloth: Registered output gradient hook on `{module_name}` input embeddings.")
                    still_need_patching = False
                except Exception as exception:
                    logger.warning(
                        f"Unsloth: Failed to register input-embedding hook for `{module_name}`: {exception}. "
                        "Falling back to pre-forward hook."
                    )
        pass

        frontend = _frozen_frontend(module) if still_need_patching else None
        if frontend is not None:
            register_other_hooks(
                "requires_grad_frontend_hook",
                "requires_grad_frontend_hook",
                frontend,
                "_forward_hooks",
            )
            frontend.register_forward_hook(requires_grad_frontend_hook)
            logger.info(f"Unsloth: Registered output gradient hook on `{module_name}`'s frozen front end.")
            still_need_patching = False
        pass

        if still_need_patching:
            register_other_hooks(
                "requires_grad_pre_hook",
                "requires_grad_pre_hook",
                module,
                "_forward_pre_hooks",
            )
            module.register_forward_pre_hook(requires_grad_pre_hook, with_kwargs=True)
            for child in _frozen_patch_embeddings(module):
                name = "_patch_embedding_hook"
                register_other_hooks(name, name, child, "_forward_hooks")
                child.register_forward_hook(_patch_embedding_hook, with_kwargs=True)
            logger.info(f"Unsloth: Registered pre-forward gradient hook on `{module_name}`.")
            # Tower fed only token ids with no get_input_embeddings (Dia's encoder): the pre-hook gets no float input,
            # so its checkpointed layers would get no gradients; hook its own Embedding.
            embedding = next((c for c in module.children() if isinstance(c, torch.nn.Embedding)), None)
            if embedding is not None:
                register_other_hooks(
                    "requires_grad_post_hook",
                    "requires_grad_post_hook",
                    embedding,
                    "_forward_hooks",
                )
                embedding.register_forward_hook(requires_grad_post_hook_eager)
        pass

_TEXT_DECODER_NAMES = (
    (("model.language_model.", "model."),),
    (("model.text_model.", "model."),),
    (("language_model.model.", "model."), ("language_model.lm_head", "lm_head")),
    # The full model itself, as transformers before 4.52 named it.
    (("language_model.model.", "model.language_model."), ("language_model.lm_head", "lm_head"),
     ("vision_tower.", "model.vision_tower."), ("multi_modal_projector.", "model.multi_modal_projector.")),
    (("visual.", "model.visual."), ("model.", "model.language_model.")),  # the same for Qwen2-VL and Qwen2.5-VL
)


def _saved_adapter_keys(adapter_name, subfolder = None, **hub_kwargs):
    folder = os.path.join(adapter_name, subfolder or "")
    for filename in ("adapter_model.safetensors", "adapter_model.bin"):
        if os.path.isdir(folder):
            path = os.path.join(folder, filename)
            if not os.path.isfile(path):
                continue
        else:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import EntryNotFoundError
            try:
                path = hf_hub_download(adapter_name, filename, subfolder = subfolder, **hub_kwargs)
            except EntryNotFoundError:
                continue
        if filename.endswith(".bin"):
            keys = list(torch.load(path, map_location = "cpu", mmap = True, weights_only = True))
        else:
            from safetensors import safe_open
            with safe_open(path, framework = "pt") as f:
                keys = list(f.keys())
        return [key.removeprefix("base_model.model.") for key in keys]
    return []


def _pattern_per_layer(patterns, renamed, rename):
    """rank_pattern / alpha_pattern (PEFT: the first key matching the end of a name wins) for renamed layers."""
    out = {}
    for old, new in renamed.items():
        key = next((key for key in patterns if re.match(rf"(.*\.)?({key})$", old)), None)
        if key is not None:
            out[re.escape(new)] = patterns[key]
    for key, value in patterns.items():
        out.setdefault(rename(key), value)
    return out


def adapter_layout_kwargs(model, adapter_name, config = None, **hub_kwargs):
    """PeftModel.from_pretrained kwargs when the saved LoRA names differ (vision vs text decoder); {} otherwise."""
    try:
        keys = _saved_adapter_keys(adapter_name, **hub_kwargs)
    except Exception:
        return {}
    paths = {key.split(".lora_", 1)[0].split(".base_layer", 1)[0] for key in keys if ".lora_" in key}
    modules = dict(model.named_modules())
    own_mapping = getattr(model, "_checkpoint_conversion_mapping", None) or {}

    def converted(path):
        for pattern, new in own_mapping.items():
            name, count = re.subn(pattern, new, path)
            if count:
                return name
        return path

    lost = [path for path in paths if path not in modules and converted(path) not in modules]
    names = [pairs for full in _TEXT_DECODER_NAMES for pairs in (full, tuple((b, a) for a, b in full))]

    def rename(name, pairs = None):
        for old, new in renames if pairs is None else pairs:
            for a, b in ((old, new), (re.escape(old), re.escape(new))):
                if name.startswith(a):
                    return b + name[len(a):]
        return name

    placed = [sum(rename(path, pairs) in modules for path in lost) for pairs in names]
    if not max(placed):
        return {}
    renames = names[placed.index(max(placed))]

    try:
        if config is None:
            from peft import PeftConfig
            config = PeftConfig.from_pretrained(adapter_name, **hub_kwargs)
        renamed = {path: next((n for n in (path, rename(path), converted(path)) if n in modules), None) for path in paths}
        renamed = {path: name for path, name in renamed.items() if name}
        config = copy.deepcopy(config)
        config.target_parameters = [rename(t) for t in getattr(config, "target_parameters", None) or ()] or None
        stacks = tuple(config.target_parameters or ())
        # Exact names: a saved regex names the other layout, and a bare q_proj is in the vision tower too.
        config.target_modules = {
            name for name in renamed.values() if not any(f"{name}.{t.rsplit('.', 1)[-1]}".endswith(t) for t in stacks)
        }
        for field in ("rank_pattern", "alpha_pattern"):
            if getattr(config, field, None):
                setattr(config, field, _pattern_per_layer(getattr(config, field), renamed, rename))
        if getattr(config, "modules_to_save", None):
            config.modules_to_save = [rename(name) for name in config.modules_to_save]
        if isinstance(getattr(config, "trainable_token_indices", None), dict):
            config.trainable_token_indices = {rename(k): v for k, v in config.trainable_token_indices.items()}
        # Already applied in the exact names.
        for field in ("layers_to_transform", "layers_pattern", "exclude_modules"):
            setattr(config, field, None)
    except Exception as error:
        logger.warning(f"Unsloth: Could not map the LoRA in {adapter_name} to {type(model).__name__}: {error}")
        return {}
    print(f"Unsloth: This LoRA was saved with other layer names. Mapped {len(renamed)} layers to "
          f"{type(model).__name__}.")
    mapping = {"^" + re.escape(old): new for old, new in renames}
    mapping.update(own_mapping)
    return {"config": config, "key_mapping": mapping}


@contextlib.contextmanager
def report_unplaced_adapter_tensors():
    """Around PeftModel.from_pretrained: say so when saved tensors have no place in the model (PEFT < 0.22 is silent)."""
    from peft import PeftModel
    original = PeftModel.load_adapter

    def load_adapter(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        lost = list(getattr(result, "unexpected_keys", None) or ())
        towers = [key for key in lost if re.search("vis(ion|ual)|audio|image|multi_modal", key)]
        kind = type(self.get_base_model()).__name__
        if towers and not any(re.search("vis(ion|ual)|audio", name) for name, _ in self.named_modules()):
            print(f"Unsloth: Only the text part of the model is loaded ({kind}), so {len(towers)} saved adapter "
                  "tensors of its vision or audio part are NOT used.")
            lost = [key for key in lost if key not in towers]
        if lost:
            print(f"Unsloth: Warning: {len(lost)} saved adapter tensors have no place in {kind} and are NOT used, "
                  f"for example {lost[0].removeprefix('base_model.model.')}.")
        return result

    PeftModel.load_adapter = load_adapter
    try:
        yield
    finally:
        PeftModel.load_adapter = original


# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
