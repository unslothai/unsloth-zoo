# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import math
import os
import re
import shutil
import uuid

PEFT_WEIGHTS_FILE = "adapter_model.safetensors"
MLX_WEIGHTS_FILE = "adapters.safetensors"
_PEFT_PREFIX = "base_model.model."

def _resolve_pattern(patterns, module_path):
    if not patterns:
        return None
    for key, value in patterns.items():
        try:
            if re.match(rf"(.*\.)?({key})$", module_path):
                return value
        except re.error:
            raise ValueError(
                f"Unsloth MLX: PEFT pattern key {key!r} is not a valid "
                f"regular expression; fix rank_pattern/alpha_pattern in "
                f"adapter_config.json."
            )
    return None


def _tensor_backend():
    try:
        import mlx.core as mx

        def _load(path):
            return dict(mx.load(str(path)))

        def _save(path, tensors, metadata=None):
            mx.save_safetensors(str(path), tensors, metadata=metadata)

        return "mlx", _load, _save, lambda t: t.T, mx.concatenate
    except ImportError:
        pass
    try:
        import torch
        from safetensors.torch import load_file, save_file

        def _transpose(t):
            return t.transpose(0, 1).contiguous()

        def _save(path, tensors, metadata=None):
            save_file(tensors, str(path), metadata=metadata)

        return "torch", load_file, _save, _transpose, torch.cat
    except ImportError:
        raise ImportError(
            "Unsloth MLX: adapter conversion needs mlx (Apple hosts) or "
            "torch + safetensors (other hosts) for bf16-safe tensor IO; "
            "the safetensors numpy backend cannot represent bfloat16."
        )


def detect_adapter_format(path):
    """Return 'peft' or 'mlx' for an adapter directory; refuse ambiguity."""
    has_peft = os.path.exists(os.path.join(path, PEFT_WEIGHTS_FILE))
    has_mlx = os.path.exists(os.path.join(path, MLX_WEIGHTS_FILE))
    if has_peft and has_mlx:
        raise ValueError(
            f"Unsloth MLX: {path!r} contains both {PEFT_WEIGHTS_FILE} and "
            f"{MLX_WEIGHTS_FILE}; cannot tell which adapter is current. "
            "Remove one of the weight files."
        )
    if has_peft:
        return "peft"
    if has_mlx:
        return "mlx"
    raise FileNotFoundError(
        f"Unsloth MLX: no adapter weights ({PEFT_WEIGHTS_FILE} or "
        f"{MLX_WEIGHTS_FILE}) found in {path!r}."
    )


_PEFT_HANDLED_KEYS = {
    "peft_type", "r", "lora_alpha", "use_rslora", "lora_dropout",
    "target_modules", "base_model_name_or_path", "revision",
    "rank_pattern", "alpha_pattern", "layers_to_transform", "layers_pattern",
    "use_dora",
    "modules_to_save",
}
def _reject_dora_dropout(cfg):
    if cfg.get("use_dora") and float(cfg.get("lora_dropout") or 0.0) > 0:
        raise ValueError(
            "Unsloth MLX: use_dora with nonzero lora_dropout cannot be "
            "converted; peft and mlx-lm apply DoRA dropout with different "
            "training-mode formulas. Zero the dropout before converting."
        )
_PEFT_NEUTRAL_KEYS = {
    "task_type", "inference_mode", "init_lora_weights", "peft_version",
    "auto_mapping", "fan_in_fan_out", "exclude_modules",
    "eva_config",
    "qalora_group_size",
    "megatron_core",
}
_PEFT_REJECTED_KEYS = {
    "target_parameters": "expert-parameter (MoE) LoRA is not supported on "
                         "the MLX backend yet",
    "alora_invocation_tokens": "aLoRA adapters activate conditionally; "
                               "converting would silently make them "
                               "always-on",
    "trainable_token_indices": "trainable token indices are not supported "
                               "on the MLX backend",
    "megatron_config": "megatron-format adapters are not supported on the "
                       "MLX backend",
    "layer_replication": "layer_replication adapters remap base layers and "
                         "cannot bind onto the unmodified model",
    "use_qalora": "QALoRA adapters are not plain LoRA and are not supported "
                  "on the MLX backend",
    "lora_bias": "lora_bias (trainable LoRA bias) is not supported on the "
                 "MLX backend",
}


def _is_empty(value):
    return value in (None, False, 0, 0.0, "", "none") or value == [] or value == {}


def normalize_peft_adapter_config(cfg, adapter_dir=None):
    """Validate a PEFT LoraConfig dict for MLX import; raise ValueError naming the first unsupported field."""
    peft_type = cfg.get("peft_type", "")
    if str(getattr(peft_type, "value", peft_type)).upper() != "LORA":
        raise ValueError(
            f"Unsloth MLX: only peft_type='LORA' adapters can be imported; "
            f"got {cfg.get('peft_type')!r}."
        )
    task_type = cfg.get("task_type")
    task_type = getattr(task_type, "value", task_type)
    if task_type is not None and str(task_type).upper() != "CAUSAL_LM":
        raise ValueError(
            f"Unsloth MLX: task_type={task_type!r} adapters cannot be "
            "imported; the MLX backend serves CAUSAL_LM only."
        )
    _reject_dora_dropout(cfg)
    if cfg.get("bias") not in (None, "none"):
        raise ValueError(
            "Unsloth MLX: PEFT LoRA bias terms (bias="
            f"{cfg.get('bias')!r}) are not supported on the MLX backend."
        )
    for key, reason in _PEFT_REJECTED_KEYS.items():
        if not _is_empty(cfg.get(key)):
            raise ValueError(
                f"Unsloth MLX: cannot import this PEFT adapter: {reason} "
                f"(adapter_config.json field {key!r})."
            )
    init_mode = cfg.get("init_lora_weights")
    init_norm = init_mode.lower() if isinstance(init_mode, str) else ""
    if init_norm == "mica":
        raise ValueError(
            "Unsloth MLX: MiCA adapters (init_lora_weights='mica') train only "
            "lora_A with lora_B frozen; MLX LoRA would train both, so they "
            "cannot be imported."
        )
    if not _is_empty(cfg.get("loftq_config")) or init_norm == "loftq":
        _named = "LoftQ"
    elif init_norm.startswith(("pissa", "corda")) or init_norm == "olora":
        _named = f"init_lora_weights={init_mode!r}"
    else:
        _named = None
    if _named:
        raise ValueError(
            f"Unsloth MLX: {_named} adapters assume a base mutated at "
            "initialization; re-save converted to plain LoRA."
        )
    known = _PEFT_HANDLED_KEYS | _PEFT_NEUTRAL_KEYS | set(_PEFT_REJECTED_KEYS)
    known |= {"bias", "loftq_config"}
    for key, value in cfg.items():
        if key in known or _is_empty(value):
            continue
        raise ValueError(
            f"Unsloth MLX: PEFT adapter_config.json field {key!r}="
            f"{value!r} is not understood by the MLX importer; refusing to "
            "import an adapter whose semantics would be dropped."
        )
    normalized = dict(cfg)
    if cfg.get("revision") and not normalized.get("base_model_revision"):
        normalized["base_model_revision"] = cfg["revision"]
    normalized["_unsloth_peft_import"] = True
    if adapter_dir is not None:
        index_file = os.path.join(adapter_dir, "adapter_model.safetensors.index.json")
        if os.path.exists(index_file):
            raise ValueError(
                "Unsloth MLX: sharded PEFT adapters "
                "(adapter_model.safetensors.index.json) are not supported."
            )
    return normalized


def _effective_scale(cfg, module_path, rank):
    alpha = _resolve_pattern(cfg.get("alpha_pattern"), module_path)
    if alpha is None:
        alpha = cfg.get("lora_alpha", rank)
    denom = math.sqrt(rank) if cfg.get("use_rslora") else rank
    return float(alpha) / float(denom)


def _matches_module_path(cand, name):
    """True when ``cand`` equals ``name`` or contains ``name`` on dot-delimited segment boundaries."""
    if not name:
        return False
    return (
        cand == name
        or cand.endswith("." + name)
        or cand.startswith(name + ".")
        or ("." + name + ".") in cand
    )


def group_peft_lora_pairs(tensors, cfg=None):
    """Split raw PEFT tensors into (pairs, full_state, rejected)."""
    cfg = cfg or {}
    m2s_paths = set(cfg.get("modules_to_save") or [])

    def _m2s_hit(cand):
        for m2s in m2s_paths:
            if _matches_module_path(cand, m2s):
                return m2s
        return None

    pairs = {}
    full_state = {}
    rejected = {}
    for key, tensor in tensors.items():
        if re.match(
            rf"^{re.escape(_PEFT_PREFIX)}(.+)\.lora_embedding_(A|B)$", key
        ):
            rejected[key] = (
                "embedding LoRA, which this converter does not support; "
                "retrain without the embedding in target_modules"
            )
            continue
        mag = re.match(
            rf"^{re.escape(_PEFT_PREFIX)}(.+)\.lora_magnitude_vector(?:\.weight)?$",
            key,
        )
        if mag is not None:
            pairs.setdefault(mag.group(1), {})["M"] = tensor
            continue
        m = re.match(
            rf"^{re.escape(_PEFT_PREFIX)}(.+)\.lora_(A|B)\.weight$", key
        )
        if m is not None:
            pairs.setdefault(m.group(1), {})[m.group(2)] = tensor
            continue
        fs = re.match(
            rf"^{re.escape(_PEFT_PREFIX)}(.+)\.(weight|bias)$", key
        )
        if fs is not None:
            fs_path, tname = fs.group(1), fs.group(2)
            if fs_path.endswith(".base_layer"):
                fs_path = fs_path[: -len(".base_layer")]
                if not _is_auto_saved_module_path(fs_path):
                    rejected[key] = (
                        "auto-saved base state on a module that is not the "
                        "input embedding or output head"
                    )
                    continue
                full_state.setdefault(fs_path, {})[tname] = tensor
                full_state[fs_path]["__origin__"] = "embedding_auto"
                continue
            for _marker in (".modules_to_save", ".original_module"):
                _idx = fs_path.find(_marker)
                if _idx > 0 and _m2s_hit(fs_path[:_idx]) is not None:
                    _after = fs_path[_idx + len(_marker):]
                    if _after and not _after.startswith("."):
                        continue
                    _rem = _after.lstrip(".")
                    if _rem and "." in _rem:
                        rejected[key] = (
                            "wrapper-internal duplicate of a composite "
                            "modules_to_save entry cannot be attributed"
                        )
                        fs_path = None
                        break
                    _base_path = fs_path[:_idx]
                    if _marker == ".modules_to_save":
                        _slot = full_state.setdefault(_base_path, {})
                        if tname in _slot and not _tensors_equal(
                            _slot[tname], tensor
                        ):
                            rejected[key] = (
                                "disagrees with the module's canonical "
                                "snapshot tensor; the adapter file is "
                                "inconsistent"
                            )
                        else:
                            _slot.setdefault(tname, tensor)
                            _slot["__origin__"] = "modules_to_save"
                    fs_path = None
                    break
            if fs_path is None:
                continue
            if _m2s_hit(fs_path) is not None:
                _slot = full_state.setdefault(fs_path, {})
                if tname in _slot and not _tensors_equal(_slot[tname], tensor):
                    rejected[key] = (
                        "disagrees with the module's duplicate snapshot "
                        "tensor; the adapter file is inconsistent"
                    )
                    continue
                _slot[tname] = tensor
                _slot["__origin__"] = "modules_to_save"
                continue
            if _is_auto_saved_module_path(fs_path):
                full_state.setdefault(fs_path, {})[tname] = tensor
                full_state[fs_path]["__origin__"] = "embedding_auto"
                continue
        rejected[key] = "not a recognized PEFT adapter key"
        continue
    has_mag = {p for p, v in pairs.items() if "M" in v}
    for path, pair in pairs.items():
        if "A" not in pair or "B" not in pair:
            rejected[f"{_PEFT_PREFIX}{path}.lora_*"] = (
                "incomplete lora_A/lora_B pair"
            )
    _linear_pairs = {p for p, v in pairs.items() if "A" in v}
    if has_mag and has_mag != _linear_pairs:
        rejected[f"{_PEFT_PREFIX}<mixed>.lora_magnitude_vector"] = (
            "magnitudes present on only some modules; peft DoRA is all-or-"
            "nothing"
        )
        pairs = {}
    for _p, _v in pairs.items():
        _bad = sorted(
            k for k in ("A", "B", "M")
            if k in _v and not _is_float_dtype(_v[k])
        )
        if _bad:
            rejected[f"{_PEFT_PREFIX}{_p}.lora_*"] = (
                f"non-floating adapter factor dtype(s) "
                f"({', '.join(str(_v[k].dtype) for k in _bad)}); LoRA "
                "factors must be floating point"
            )
    pairs = {p: v for p, v in pairs.items() if "A" in v and "B" in v}
    _m2s_snapshot_paths = [
        p for p, v in full_state.items()
        if v.get("__origin__") == "modules_to_save"
    ]

    def _name_credited(name):
        return any(
            _matches_module_path(cand, name) for cand in _m2s_snapshot_paths
        )

    for _name in sorted(m2s_paths):
        if not _name_credited(_name):
            rejected[f"modules_to_save:{_name}"] = (
                "adapter_config lists this module under modules_to_save "
                "but the weight file carries no tensors for it"
            )
    return pairs, full_state, rejected


def _raise_rejected(rejected, where):
    preview = "; ".join(f"{k}: {v}" for k, v in list(rejected.items())[:5])
    if len(rejected) > 5:
        preview += f"; ... (+{len(rejected) - 5} more)"
    raise ValueError(
        f"Unsloth MLX: {where} contains adapter tensors that cannot be "
        f"converted as plain linear LoRA ({preview}). No partial conversion "
        "is performed."
    )


def _require_fresh_destination(dst):
    if os.path.lexists(dst):
        raise ValueError(
            f"Unsloth MLX: destination {dst!r} already exists. Adapter "
            "conversion creates its own fresh directory so two formats can "
            "never mix in one place; pass a path that does not exist yet."
        )


def _num_hidden_layers(base_config):
    for holder in (base_config, base_config.get("text_config") or {}):
        for key in ("num_hidden_layers", "num_layers"):
            if isinstance(holder, dict) and holder.get(key) is not None:
                return int(holder[key])
    raise ValueError(
        "Unsloth MLX: base config lacks num_hidden_layers (top-level or "
        "text_config); cannot synthesize mlx-lm adapter metadata."
    )


def convert_peft_dir_to_mlx(src, dst, base_config, module_names=None):
    """Convert a PEFT LoRA directory to an mlx-lm adapter directory."""
    detect_adapter_format(src)
    backend, load_file, save_file, transpose, _ = _tensor_backend()
    with open(os.path.join(src, "adapter_config.json"), "r") as f:
        cfg = normalize_peft_adapter_config(json.load(f), adapter_dir=src)
    tensors = load_file(os.path.join(src, PEFT_WEIGHTS_FILE))
    pairs, full_state, rejected = group_peft_lora_pairs(tensors, cfg)
    if rejected:
        _raise_rejected(rejected, f"{src!r}")
    if not pairs:
        raise ValueError(f"Unsloth MLX: {src!r} has no LoRA tensor pairs.")
    peft_paths = {}
    dense = base_config.get("model_type") == "granitemoehybrid" and not base_config.get("num_local_experts")
    if dense or module_names is not None:
        pairs, peft_paths = _split_granite_mlp(pairs, module_names, src)

    out = {}
    ranks, scales = {}, {}
    fs_origins = {}
    _base_ties = _config_ties_word_embeddings(base_config)
    if _base_ties:
        _m2s_emb = sorted(
            p for p, v in full_state.items()
            if v.get("__origin__") == "modules_to_save"
            and _names_embedding_or_head(p, v.get("weight"), base_config)
        )
        if _m2s_emb:
            raise ValueError(
                f"Unsloth MLX: {_m2s_emb} carry {_TIED_FULL_STATE_REASON}."
            )
    for path, entries in sorted(full_state.items()):
        if (
            _base_ties
            and entries["__origin__"] == "embedding_auto"
            and _leaf_in(path, _OUTPUT_HEAD_LEAF_NAMES)
        ):
            _emb_matches = [
                v for p, v in full_state.items()
                if _leaf_in(p, _EMBEDDING_LEAF_NAMES)
            ]
            if len(_emb_matches) > 1:
                raise ValueError(
                    f"Unsloth MLX: {path} is a tied output-head snapshot "
                    "but the artifact carries multiple embed_tokens "
                    "snapshots; the duplicate cannot be attributed."
                )
            _err = _tied_head_fold_error(
                path, entries, (_emb_matches or [{}])[0].get("weight"),
                _tensors_equal,
            )
            if _err:
                raise ValueError(f"Unsloth MLX: {_err}.")
            continue
        fs_origins[path] = entries["__origin__"]
        _kp = f"{path}.linear" if path in pairs else path
        for tname, tensor in entries.items():
            if tname == "__origin__":
                continue
            if not _is_float_dtype(tensor):
                raise ValueError(
                    f"Unsloth MLX: {path}.{tname} holds non-floating "
                    f"({getattr(tensor, 'dtype', '?')}) full-module state; "
                    "the artifact cannot restore as module state."
                )
            out[f"{_kp}.{tname}"] = tensor
    for path in sorted(pairs):
        a, b = pairs[path]["A"], pairs[path]["B"]
        rank = _lora_pair_rank(path, a, b, 0)
        factor = transpose(a)
        if backend == "torch" and path in peft_paths and path.endswith(".up_proj") and a.T.is_contiguous():
            factor = factor.clone()
        out[f"{path}.lora_a"] = factor
        out[f"{path}.lora_b"] = transpose(b)
        mag = pairs[path].get("M")
        if cfg.get("use_dora") and mag is None:
            raise ValueError(
                f"Unsloth MLX: use_dora is set but {path} has no magnitude "
                "vector; the config and weights disagree."
            )
        if mag is not None and not cfg.get("use_dora"):
            raise ValueError(
                f"Unsloth MLX: {path} carries a DoRA magnitude but the "
                "config does not set use_dora; the artifact is inconsistent."
            )
        if mag is not None:
            _check_dora_magnitude(path, mag, int(b.shape[0]))
            out[f"{path}.m"] = mag
        ranks[path] = rank
        scales[path] = _effective_scale(cfg, peft_paths.get(path, path), pairs[path].get("file_rank", rank))
    uniform_rank = len(set(ranks.values())) == 1
    uniform_scale = len(set(scales.values())) == 1
    any_path = next(iter(sorted(ranks)))
    _is_dora = bool(cfg.get("use_dora"))
    mlx_cfg = {
        "fine_tune_type": "dora" if _is_dora else "lora",
        "peft_type": "LORA",
        "num_layers": _num_hidden_layers(base_config),
        "base_model_name_or_path": cfg.get("base_model_name_or_path", ""),
        "lora_parameters": {
            "rank": ranks[any_path],
            "scale": scales[any_path],
            "dropout": float(cfg.get("lora_dropout") or 0.0),
            "keys": sorted(ranks),
        },
        "unsloth_mlx_lora_module_paths": sorted(ranks),
    }
    if cfg.get("base_model_revision"):
        mlx_cfg["base_model_revision"] = cfg["base_model_revision"]
    mlx_cfg["unsloth_peft_converted"] = True
    if fs_origins:
        mlx_cfg["full_state_modules"] = fs_origins
    if not (uniform_rank and uniform_scale):
        mlx_cfg["unsloth_mlx_lora_module_ranks"] = ranks
        mlx_cfg["unsloth_mlx_lora_module_scales"] = scales
        mlx_cfg["unsloth_mlx_requires_unsloth_loader"] = True
        print(
            "Unsloth: this adapter uses per-module ranks/alphas; the MLX "
            "copy needs Unsloth to load (stock mlx-lm assumes one global "
            "rank/scale)."
        )
    return _publish_adapter_dir(dst, MLX_WEIGHTS_FILE, out, mlx_cfg, save_file)


def _names_embedding_or_head(path, weight=None, config=None):
    shape = tuple(getattr(weight, "shape", ()) or ())
    if len(shape) == 2:
        for scope in ((config or {}).get("text_config") or {}, config or {}):
            if isinstance(scope, dict) and scope.get("vocab_size"):
                return int(shape[0]) == int(scope["vocab_size"]) or _leaf_in(
                    path, _EMBEDDING_LEAF_NAMES + _OUTPUT_HEAD_LEAF_NAMES
                )
    return _leaf_in(path, _EMBEDDING_LEAF_NAMES + _OUTPUT_HEAD_LEAF_NAMES)


def _full_state_owner(path, recorded):
    if path in recorded:
        return path
    for inner in (".embedding", ".linear"):
        if path.endswith(inner) and path[: -len(inner)] in recorded:
            return path[: -len(inner)]
    return None


def _validate_full_state_origins(fs_origins):
    bad = {
        p: o for p, o in fs_origins.items()
        if o not in ("modules_to_save", "embedding_auto")
    }
    if bad:
        raise ValueError(
            f"Unsloth MLX: full_state_modules carries unknown origin tag(s) "
            f"{bad}; expected 'modules_to_save' or 'embedding_auto'."
        )


def _tensors_equal(a, b):
    if tuple(getattr(a, "shape", ())) != tuple(getattr(b, "shape", ())):
        return False
    if getattr(a, "dtype", None) != getattr(b, "dtype", None):
        return False
    return bool((a == b).all())


def _tied_head_fold_error(path, entries, emb_weight, equal):
    extra = sorted(set(entries) - {"__origin__", "weight"})
    if extra:
        return (
            f"{path} (tied output-head snapshot carries {extra}; a tied "
            "embedding has no slot for them)"
        )
    snapshot = entries.get("weight")
    if snapshot is None or not _is_float_dtype(snapshot):
        return (
            f"{path} (tied output-head snapshot is missing or non-floating)"
        )
    if emb_weight is None or not equal(emb_weight, snapshot):
        return (
            f"{path} (tied output-head snapshot differs from the tied "
            "embedding; a tied model has no independent head)"
        )
    return None


def _lora_pair_rank(path, a, b, rank_axis):
    _a, _b, _why = (
        ("lora_A", "lora_B", "not plain linear LoRA") if rank_axis == 0
        else ("lora_a", "lora_b", "switch/MoE LoRA cannot be exported")
    )
    if getattr(a, "ndim", 0) != 2 or getattr(b, "ndim", 0) != 2:
        raise ValueError(
            f"Unsloth MLX: {path} carries non-2-D LoRA factors ({_a} ndim "
            f"{getattr(a, 'ndim', '?')}, {_b} ndim {getattr(b, 'ndim', '?')}); "
            f"{_why}."
        )
    rank = int(a.shape[rank_axis])
    other = int(b.shape[1 - rank_axis])
    if other != rank:
        raise ValueError(
            f"Unsloth MLX: {path} has {_a} rank {rank} but {_b} rank "
            f"{other}; the adapter file is inconsistent."
        )
    return rank


def _check_dora_magnitude(path, mag, out_dim):
    if getattr(mag, "ndim", 0) != 1 or int(mag.shape[0]) != out_dim:
        raise ValueError(
            f"Unsloth MLX: {path} DoRA magnitude shape "
            f"{tuple(getattr(mag, 'shape', ()))} does not match the module "
            f"out-dim {out_dim}."
        )


def _publish_adapter_dir(dst, weights_name, tensors, cfg, save_file):
    dst = os.fspath(dst)
    _require_fresh_destination(dst.rstrip(os.sep) or dst)
    dst = os.path.realpath(dst)
    _require_fresh_destination(dst)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    tmp = f"{dst}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    created = False
    try:
        os.makedirs(tmp)
        created = True
        save_file(os.path.join(tmp, weights_name), tensors)
        with open(os.path.join(tmp, "adapter_config.json"), "w") as f:
            json.dump(cfg, f, indent=2, sort_keys=True)
        try:
            os.rename(tmp, dst)
        except OSError as exc:
            raise ValueError(
                f"Unsloth MLX: destination {dst!r} appeared concurrently "
                "and is not empty; refusing to mix adapter artifacts."
            ) from exc
    finally:
        if created:
            shutil.rmtree(tmp, ignore_errors=True)
    return dst


def _is_float_dtype(tensor):
    """Full-module state must be float; packed or boolean tensors cannot restore."""
    return "float" in str(getattr(tensor, "dtype", "")).lower()


_EMBEDDING_LEAF_NAMES = (
    "embed_tokens", "tok_embeddings", "token_embeddings", "wte",
    "embed_in", "word_embeddings", "embeddings", "embedding",
)
_OUTPUT_HEAD_LEAF_NAMES = ("lm_head", "output", "embed_out")


_TIED_FULL_STATE_REASON = (
    "full-module state for a tied embedding or output head, which peft and "
    "mlx-lm cannot represent the same way"
)


def _leaf_in(path, names):
    return path.rsplit(".", 1)[-1] in names


def _is_auto_saved_module_path(path):
    if any(segment.isdigit() for segment in path.split(".")):
        return False
    return _leaf_in(
        path, _EMBEDDING_LEAF_NAMES + _OUTPUT_HEAD_LEAF_NAMES + ("ff_out",)
    )


def _config_ties_word_embeddings(config):
    config = config or {}
    text_config = config.get("text_config")
    if isinstance(text_config, dict) and "tie_word_embeddings" in text_config:
        return bool(text_config["tie_word_embeddings"])
    if "tie_word_embeddings" in config:
        return bool(config["tie_word_embeddings"])
    return True


# Families not listed are refused: a wrong prefix gives an adapter that binds to nothing.
_MLX_VLM_TEXT_PREFIX = "language_model.model."
_MLX_VLM_TEXT_STACK = re.compile(r"^language_model\.model\.layers\.\d+\.")
_VLM_TEXT_DECODER_PEFT_PREFIX = {
    "gemma3": "model.language_model.",
    "gemma3n": "model.language_model.",
    "gemma4": "model.language_model.",
    "llava": "model.language_model.",
    "mistral3": "model.language_model.",
    "paligemma": "model.language_model.",
    "qwen2_vl": "model.language_model.",
    "qwen2_5_vl": "model.language_model.",
    "qwen3_vl": "model.language_model.",
    "qwen3_vl_moe": "model.language_model.",
    "qwen3_5": "model.language_model.",
    "qwen3_5_moe": "model.language_model.",
    "llama4": "language_model.model.",
}
_NON_TEXT_TOWER_PREFIXES = (
    "vision_tower.", "vision_model.", "visual.", "audio_tower.", "audio_model.",
    "multi_modal_projector.", "mm_projector.", "embed_vision.", "embed_audio.",
    "vision_adapter.", "vision_projection.",
)


def _vlm_text_decoder_prefix(model_type):
    return _VLM_TEXT_DECODER_PEFT_PREFIX.get(str(model_type or "").lower())


# Order matters: the first pair whose renamed name exists in the model wins.
_PEFT_TO_MLX_VLM_PREFIXES = (
    ("model.language_model.", _MLX_VLM_TEXT_PREFIX),
    ("model.", _MLX_VLM_TEXT_PREFIX),
    ("model.", ""),
    ("model.visual.", "vision_tower."),
    ("visual.", "vision_tower."),
    ("model.vision_tower.", "vision_tower.vision_model."),
    ("lm_head", "language_model.lm_head"),
)


def peft_spellings(path):
    # The trailing dot also matches a prefix's own module, such as vision_tower.
    dotted = path + "."
    return [path] + [
        (peft + dotted[len(mlx):])[:-1] for peft, mlx in _PEFT_TO_MLX_VLM_PREFIXES if dotted.startswith(mlx)
    ]


def _split_granite_mlp(entries, module_names, adapter_dir):
    split, origins = dict(entries), {}
    for path, value in entries.items():
        match = re.match(r"^(model\.layers\.\d+)\.shared_mlp\.(input|output)_linear$", path)
        if not match or "B" not in value:
            continue
        prefix = f"{match[1]}.mlp."
        if module_names is not None and (path in module_names or prefix + "gate_proj" not in module_names):
            continue
        split.pop(path)
        if match[2] == "output":
            parts = {"down_proj": value}
        else:
            half = value["B"].shape[0] // 2
            parts = {leaf: {k: v if k == "A" else v[rows] for k, v in value.items()}
                     for leaf, rows in (("gate_proj", slice(None, half)), ("up_proj", slice(half, None)))}
        for leaf, pair in parts.items():
            target = prefix + leaf
            if target in split:
                raise ValueError(f"Unsloth MLX: the adapter names {target!r} twice.")
            split[target], origins[target] = pair, path
    if origins and adapter_dir is not None:
        from safetensors import safe_open
        with safe_open(os.path.join(adapter_dir, PEFT_WEIGHTS_FILE), framework="np") as f:
            spans = json.loads((f.metadata() or {}).get("unsloth_granite_ranks", "{}"))
        for path in spans.keys() & split.keys():
            start, end = spans[path]
            pair = split[path]
            a, b = pair["A"], pair["B"]
            rank = _lora_pair_rank(path, a, b, 0)
            if not 0 <= start <= end <= rank or bool(b[:, :start].any()) or bool(b[:, end:].any()):
                continue
            if start == end:
                del split[path]
            else:
                split[path] = {**pair, "A": a[start:end], "B": b[:, start:end], "file_rank": rank}
    return split, origins


def _fuse_granite_mlp(pairs, peft_names, scales, default_scale, concat):
    from collections import Counter
    scales.update({path: float(scales.get(path, default_scale)) for path in pairs})
    common = Counter(scales[path] for path in pairs).most_common(1)[0][0] or 1.0
    spans = {path: (0, pair["a"].shape[1]) for path, pair in pairs.items()}
    padded = False
    for path in list(pairs):
        match = re.match(r"^(model\.layers\.\d+)\.mlp\.(gate|up|down)_proj$", path)
        if match is None or path not in pairs:
            continue
        if match[2] == "down":
            peft_names[path] = f"{match[1]}.shared_mlp.output_linear"
            continue
        names = {leaf: f"{match[1]}.mlp.{leaf}_proj" for leaf in ("gate", "up")}
        halves = {leaf: pairs.pop(name) for leaf, name in names.items() if name in pairs}
        if len(halves) == 1 and any("m_vec" in half for half in halves.values()):
            raise ValueError(
                f"Unsloth MLX: {match[1]} has DoRA on only one of gate_proj and up_proj, which are one module in "
                "transformers. Train both, or save this adapter in MLX format."
            )
        a = [half["a"] for half in halves.values()]
        b = {leaf: half["b"] * (scales[names[leaf]] / common) for leaf, half in halves.items()}
        if len(a) == 2 and _tensors_equal(*a):
            pair = {"a": a[0], "b": concat([b["gate"], b["up"]], 1)}
        else:
            rows = [concat([v, 0 * v] if leaf == "gate" else [0 * v, v], 1) for leaf, v in b.items()]
            pair = {"a": concat(a, 1), "b": concat(rows, 0)}
            # Zero B may be a trainable init, not padding; record spans, don't infer them.
            gate = b["gate"].shape[0] if "gate" in b else 0
            spans[names["gate"]] = (0, gate)
            spans[names["up"]] = (gate, pair["a"].shape[1])
            padded = True
        if all("m_vec" in half for half in halves.values()):
            pair["m_vec"] = concat([half["m_vec"] for half in halves.values()], 0)
        fused = f"{match[1]}.mlp.input_linear"
        pairs[fused], scales[fused] = pair, common
        peft_names[fused] = f"{match[1]}.shared_mlp.input_linear"
    if not padded:
        return
    rank = max(pair["a"].shape[1] for pair in pairs.values())
    for pair in pairs.values():
        a, b = pair["a"], pair["b"]
        if a.shape[1] == rank:
            continue
        zeros = -(-rank // a.shape[1]) - 1
        pair["a"] = concat([a] + [0 * a] * zeros, 1)[:, :rank]
        pair["b"] = concat([b] + [0 * b] * zeros, 0)[:rank]
    return {path: span for path, span in spans.items() if span != (0, rank)}


def rename_to_mlx_tree(entries, module_names, adapter_dir=None):
    renamed, origins = {}, {}
    entries, split_from = _split_granite_mlp(entries, module_names, adapter_dir)
    for path, value in entries.items():
        target = path
        if path not in module_names:
            for peft_prefix, mlx_prefix in _PEFT_TO_MLX_VLM_PREFIXES:
                candidate = mlx_prefix + path[len(peft_prefix):]
                if path.startswith(peft_prefix) and candidate in module_names:
                    target = candidate
                    break
        if target in renamed or (target != path and target in entries):
            raise ValueError(
                f"Unsloth MLX: the adapter names {target!r} twice, as {path!r} "
                f"and {origins.get(target, target)!r}; the file is inconsistent."
            )
        renamed[target], origins[target] = value, split_from.get(path, path)
    return renamed, origins


def _peft_module_path(path, module_types=None, model_type=None):
    """Map an MLX adapter module path to its transformers path; returns (peft_path, None) or (None, reason)."""
    if _MLX_VLM_TEXT_STACK.match(path):
        prefix = _vlm_text_decoder_prefix(model_type)
        if prefix is None:
            return None, (
                "text decoder of an mlx-vlm model whose transformers module "
                f"layout is not mapped for PEFT export (model_type="
                f"{model_type!r}); save this adapter in MLX format instead"
            )
        return prefix + path[len(_MLX_VLM_TEXT_PREFIX):], None
    if (module_types or {}).get(path) is not None or re.match(
        r"^model\.layers\.\d+\.", path
    ) is not None:
        return path, None
    if path.startswith(_NON_TEXT_TOWER_PREFIXES):
        return None, (
            "LoRA on a vision/audio tower or projector; PEFT and GGUF LoRA "
            "export only cover the text decoder, so retrain with "
            "finetune_vision_layers=False or save this adapter in MLX format"
        )
    return None, (
        "outside a Hugging-Face-mirroring transformer stack, so PEFT "
        "export could emit an adapter that binds to nothing — save "
        "this adapter in MLX format instead"
    )


def _peft_full_state_path(path, model_type=None):
    prefix = _vlm_text_decoder_prefix(model_type)
    if prefix is not None and path.startswith(_MLX_VLM_TEXT_PREFIX):
        return prefix + path[len(_MLX_VLM_TEXT_PREFIX):]
    # mlx-vlm nests the output head under language_model; these transformers families keep it at the top level.
    if prefix == "model.language_model." and path.startswith("language_model.lm_head"):
        return path[len("language_model."):]
    return path


_BASE_QUANTIZATION = "unsloth_mlx_base_quantization"
_BASE_QUANTIZATION_KEYS = (
    "base_quantization_config", "base_quantization_policy", "base_quantized_source", "base_resolved_quantization_map",
    "base_resolved_quantization_map_supports_switch", "base_resolved_quantization_map_supports_scaled_nvfp4",
    "requires_unsloth_mlx_runtime_quantization",
)


def saved_base_quantization(adapter_dir):
    """How the Mac had quantized the base of this PEFT LoRA ({} or no map: not at all), or None when it was not saved on one."""
    from safetensors import safe_open
    weights = os.path.join(adapter_dir, PEFT_WEIGHTS_FILE)
    if not os.path.exists(weights):
        return None
    with safe_open(weights, framework="np") as f:
        saved = (f.metadata() or {}).get(_BASE_QUANTIZATION)
    return None if saved is None else json.loads(saved)


def convert_mlx_dir_to_peft(src, dst, module_types=None, model_type=None):
    """model_type maps an mlx-vlm text decoder to the same family's transformers path."""
    for _path, _kind in (module_types or {}).items():
        if _kind != "linear":
            raise ValueError(
                f"Unsloth MLX: module_types[{_path!r}]={_kind!r}; expected "
                "'linear'."
            )
    detect_adapter_format(src)
    backend, load_file, save_file, transpose, concat = _tensor_backend()
    with open(os.path.join(src, "adapter_config.json"), "r") as f:
        cfg = json.load(f)
    _ft = str(cfg.get("fine_tune_type", "lora")).lower()
    if _ft not in ("lora", "dora"):
        raise ValueError(
            f"Unsloth MLX: fine_tune_type={cfg.get('fine_tune_type')!r} "
            "adapters cannot be exported to PEFT format."
        )
    fs_origins = dict(cfg.get("full_state_modules") or {})
    _trainable_auto = sorted(
        p for p in (cfg.get("full_state_trainable") or [])
        if fs_origins.get(p) != "modules_to_save"
    )
    if _trainable_auto:
        raise ValueError(
            f"Unsloth MLX: {_trainable_auto} carry trainable auto-saved "
            "full-module state, which PEFT cannot represent. Export the MLX "
            "adapter instead."
        )
    _validate_full_state_origins(fs_origins)
    tensors = load_file(os.path.join(src, MLX_WEIGHTS_FILE))
    pairs = {}
    peft_names = {}
    rejected = {}
    full_state_out = {}
    for key, tensor in tensors.items():
        fsm = re.match(r"^(.+)\.(weight|bias)$", key)
        if fsm is not None:
            _fs_path = _full_state_owner(fsm.group(1), fs_origins)
            if _fs_path is not None:
                if not _is_float_dtype(tensor):
                    raise ValueError(
                        f"Unsloth MLX: {key} holds non-floating "
                        f"({getattr(tensor, 'dtype', '?')}) full-module "
                        "state; dequantize before exporting to PEFT format."
                    )
                _slot = full_state_out.setdefault(_fs_path, {})
                _prev = _slot.get(fsm.group(2))
                if _prev is not None and not _tensors_equal(_prev, tensor):
                    raise ValueError(
                        f"Unsloth MLX: {key} disagrees with another "
                        "spelling of the same module tensor; the adapter "
                        "file is inconsistent."
                    )
                _slot[fsm.group(2)] = tensor
                continue
        magm = re.match(r"^(.+)\.m$", key)
        if magm is not None and str(cfg.get("fine_tune_type", "")).lower() == "dora":
            pairs.setdefault(magm.group(1), {})["m_vec"] = tensor
            continue
        m = re.match(r"^(.+)\.lora_(a|b)$", key)
        if m is None:
            rejected[key] = (
                "not a LoRA/DoRA adapter tensor for this artifact's "
                "fine_tune_type; full-weight state cannot be exported"
            )
            continue
        path = m.group(1)
        peft_path, why = _peft_module_path(path, module_types, model_type)
        if peft_path is None:
            rejected[key] = why
            continue
        peft_names[path] = peft_path
        pairs.setdefault(path, {})[m.group(2)] = tensor
    for path, pair in list(pairs.items()):
        if "a" not in pair or "b" not in pair:
            rejected[f"{path}.lora_*"] = "incomplete lora_a/lora_b pair"
            pairs.pop(path)
            continue
        _bad = sorted(
            k for k in ("a", "b", "m_vec")
            if k in pair and not _is_float_dtype(pair[k])
        )
        if _bad:
            rejected[f"{path}.lora_*"] = (
                f"non-floating adapter factor dtype(s) "
                f"({', '.join(str(pair[k].dtype) for k in _bad)}); LoRA "
                "factors must be floating point"
            )
            pairs.pop(path)
    if rejected:
        _raise_rejected(rejected, f"{src!r}")
    if not pairs:
        raise ValueError(f"Unsloth MLX: {src!r} has no LoRA tensor pairs.")

    scale_map = cfg.get("unsloth_mlx_lora_module_scales") or {}
    lora_params = cfg.get("lora_parameters") or {}
    global_scale = float(lora_params.get("scale", cfg.get("scale", 1.0)))
    dropout = float(lora_params.get("dropout", cfg.get("dropout", 0.0)) or 0.0)

    metadata = {}
    if model_type == "granitemoehybrid":
        scale_map = dict(scale_map)
        spans = _fuse_granite_mlp(pairs, peft_names, scale_map, global_scale, concat)
        if spans:
            metadata["unsloth_granite_ranks"] = json.dumps(spans)
    if "requires_unsloth_mlx_runtime_quantization" in cfg:
        # In the weight file: PEFT warns about config keys it does not know, and a later save replaces both at once.
        metadata[_BASE_QUANTIZATION] = json.dumps({key: cfg[key] for key in _BASE_QUANTIZATION_KEYS if key in cfg})
    if metadata:
        from functools import partial
        save_file = partial(save_file, metadata={"format": "pt", **metadata})
    out = {}
    ranks, alphas = {}, {}
    if _ft == "dora" and dropout > 0:
        raise ValueError(
            "Unsloth MLX: DoRA adapters with nonzero dropout cannot be "
            "exported; peft and mlx-lm apply DoRA dropout with different "
            "training-mode formulas."
        )
    _mag_paths = {p for p, v in pairs.items() if "m_vec" in v}
    if _ft == "dora" and _mag_paths != set(pairs):
        raise ValueError(
            "Unsloth MLX: DoRA magnitudes present on only some modules; "
            "peft applies use_dora globally, so a partial set cannot be "
            "exported."
        )
    for path in sorted(pairs):
        a, b = pairs[path]["a"], pairs[path]["b"]
        rank = _lora_pair_rank(path, a, b, 1)
        hf_path = peft_names[path]
        out[f"{_PEFT_PREFIX}{hf_path}.lora_A.weight"] = transpose(a)
        out[f"{_PEFT_PREFIX}{hf_path}.lora_B.weight"] = transpose(b)
        if "m_vec" in pairs[path]:
            _mv = pairs[path]["m_vec"]
            _check_dora_magnitude(path, _mv, int(b.shape[1]))
            out[f"{_PEFT_PREFIX}{hf_path}.lora_magnitude_vector"] = _mv
        ranks[hf_path] = rank
        scale = float(scale_map.get(path, global_scale))
        alphas[hf_path] = scale * rank
    from collections import Counter
    ref_rank = Counter(ranks.values()).most_common(1)[0][0]
    ref_alpha = Counter(alphas.values()).most_common(1)[0][0]
    peft_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": ref_rank,
        "lora_alpha": ref_alpha,
        "lora_dropout": dropout,
        "bias": "none",
        "use_rslora": False,
        "use_dora": _ft == "dora",
        "target_modules": sorted(ranks),
        "base_model_name_or_path": cfg.get("base_model_name_or_path", ""),
    }
    revision = cfg.get("base_model_revision") or cfg.get("base_model_commit_hash")
    if revision:
        peft_cfg["revision"] = revision
    if len(set(ranks.values())) > 1:
        peft_cfg["rank_pattern"] = {
            "^" + re.escape(p): r for p, r in ranks.items()
            if r != peft_cfg["r"]
        }
    if len(set(alphas.values())) > 1:
        peft_cfg["alpha_pattern"] = {
            "^" + re.escape(p): a for p, a in alphas.items()
            if a != peft_cfg["lora_alpha"]
        }
    _missing_fs = set(fs_origins) - set(full_state_out)
    if _missing_fs:
        raise ValueError(
            "Unsloth MLX: full_state_modules lists "
            f"{sorted(_missing_fs)} but the weight file carries no "
            "tensors for them; the artifact is inconsistent."
        )
    _m2s_list = sorted(
        p for p, origin in fs_origins.items() if origin == "modules_to_save"
    )
    if _m2s_list:
        peft_cfg["modules_to_save"] = [
            _peft_full_state_path(p, model_type) for p in _m2s_list
        ]
    for _p, _entries in sorted(full_state_out.items()):
        _wrapped = _p in pairs
        _hp = _peft_full_state_path(_p, model_type)
        for _tname, _tensor in sorted(_entries.items()):
            if _wrapped:
                out[f"{_PEFT_PREFIX}{_hp}.base_layer.{_tname}"] = _tensor
            else:
                out[f"{_PEFT_PREFIX}{_hp}.{_tname}"] = _tensor
    return _publish_adapter_dir(dst, PEFT_WEIGHTS_FILE, out, peft_cfg, save_file)


def export_peft_adapter(src, dst, *, base_config=None, module_types=None,
                        model_type=None):
    """Public wrapper: convert an mlx-lm adapter directory to PEFT format."""
    if base_config is not None and _config_ties_word_embeddings(base_config):
        try:
            with open(os.path.join(os.fspath(src), "adapter_config.json")) as _f:
                _src_fs = dict(json.load(_f).get("full_state_modules") or {})
        except OSError:
            _src_fs = {}
        _m2s_emb = sorted(
            p for p, o in _src_fs.items()
            if o == "modules_to_save"
            and _names_embedding_or_head(p)
        )
        if _m2s_emb:
            raise ValueError(
                f"Unsloth MLX: {_m2s_emb} carry {_TIED_FULL_STATE_REASON}."
            )
    if model_type is None and isinstance(base_config, dict):
        model_type = base_config.get("model_type")
    return convert_mlx_dir_to_peft(
        src, dst, module_types=module_types, model_type=model_type,
    )
