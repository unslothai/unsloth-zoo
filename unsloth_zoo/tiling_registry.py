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

"""Which modules are token-local and how tiled outputs recombine; patches set module._unsloth_forward."""

import contextlib
import functools
import itertools
import math
import os
import re
import threading
import types
import typing
import warnings
import weakref
from dataclasses import dataclass, field, replace
from fnmatch import fnmatch
from types import MethodType

import torch

from unsloth_zoo import sequence_tiling as _sequence_tiling
from unsloth_zoo.memory_budget import _default_target_gb, _max_flat_qlen
from unsloth_zoo.sequence_tiling import _is_compiling

__all__ = [
    "TileSpec",
    "TilePlan",
    "TilingReport",
    "PARALLEL_RULE",
    "DEFAULT_MODE",
    "parse_mode",
    "install",
    "install_module",
    "uninstall",
    "revalidate",
    "is_tiled",
    "tiled_modules",
    "lookup",
    "needs_rng_state",
    "is_off",
]

PARALLEL_RULE = (
    "Sequence tiling is per rank: it splits only the rows this rank holds. Under Ulysses context parallel the MLP "
    "sees the local sequence shard, so tiles are planned on the shard length. DDP and FSDP2 need nothing extra: "
    "parameters are used normally inside each tile, so their gradients are summed by autograd before any hook fires, "
    "and the tile function is the inner forward, so module hooks (FSDP2 all-gathers) run once per call, not per "
    "tile. Tensor parallel: Unsloth's apply_tensor_parallel regions (unsloth models/tp_native.py) hold their "
    "copy_to_tp / reduce_from_tp in the region's own forward hooks, which wrap the whole tile loop, so a tiled region "
    "still runs one all-reduce forward and one backward per call; they are tiled (UNSLOTH_TILED_MLP_TP=0 keeps them "
    "untiled). Other TP DTensor modules (torch parallelize_module, whose row-parallel all-reduce sits on a submodule "
    "and would run once per tile) stay untiled (coverage reason \"tensor parallel\") unless UNSLOTH_TILED_MLP_TP=1."
)

DEFAULT_MODE = "auto"
_MAX_TILES = 4096
_ENV_MODULES = "UNSLOTH_TILED_MLP_MODULES"
_ENV_TP = "UNSLOTH_TILED_MLP_TP"
_OLD_SUFFIXES = (".mlp", ".ffn", ".feed_forward", ".ff", ".densereludense", ".block_sparse_moe")
_CONTRACTS = ("rows", "rows_flat", "sum", "refuse")


@dataclass(frozen = True)
class TileSpec:
    """`selector`: class name, tuple of class names or `predicate(module) -> bool`. Only the first positional forward
    argument is tiled; a call with more arguments runs untiled.
    `output_contract`: per output, one of rows / rows_flat / sum / refuse; a bare tensor output uses entry 0."""
    selector: object
    output_contract: tuple = ("rows",)
    family: str = ""
    refuse: str = ""

    def __post_init__(self):
        bad = [c for c in self.output_contract if c not in _CONTRACTS]
        if bad:
            raise ValueError(f"Unsloth: unknown tiling output contract {bad}; use one of {_CONTRACTS}")
        if not self.refuse and "refuse" in self.output_contract:
            object.__setattr__(self, "refuse", "an output has no tiling contract")

    def matches(self, module):
        sel = self.selector
        if isinstance(sel, str):
            return type(module).__name__ == sel
        if isinstance(sel, (tuple, list, frozenset, set)):
            return type(module).__name__ in sel
        return bool(sel(module))


_SEQ_MIX_TOKENS = (
    "attention", "attn", "conv", "mamba", "recurren", "rnn", "lstm", "gru", "pool", "shuffle", "merger",
    "mixer", "resampler", "perceiver", "downsample", "upsample", "patchembed", "deltanet", "ssm", "scan", "rotary",
)
# Batch and instance norms mix rows through their statistics in training, so a row tile changes their output.
_SEQ_MIX_TYPES = (
    torch.nn.modules.conv._ConvNd, torch.nn.RNNBase, torch.nn.MultiheadAttention,
    torch.nn.modules.batchnorm._BatchNorm, torch.nn.modules.instancenorm._InstanceNorm,
)
_DENSE_NAME = re.compile(r"(mlp|feedforward|feed_forward|ffn|denseactdense|densereludense|densegatedactdense)$", re.I)


def _sequence_mixer(module):
    for m in module.modules():
        if isinstance(m, _SEQ_MIX_TYPES):
            return type(m).__name__
        name = type(m).__name__
        if name == "Conv1D" and type(m).__module__.startswith("transformers"):
            continue
        low = name.lower()
        if any(t in low for t in _SEQ_MIX_TOKENS):
            return name
    return None


def _is_dense_mlp(module):
    name = type(module).__name__
    if not _DENSE_NAME.search(name) or "sparse" in name.lower():
        return False
    if hasattr(module, "experts") or hasattr(module, "router"):
        return False
    return True


def _has_seq_aux_gate(module):
    # DeepSeek remote-code MoEGate: with seq_aux the aux loss is computed per sequence, which a row tile cannot see.
    gate = getattr(module, "gate", None)
    if gate is None or not isinstance(gate, torch.nn.Module):
        return False
    return bool(getattr(gate, "seq_aux", False)) and float(getattr(gate, "alpha", 0.0) or 0.0) > 0


_ROUTER = ("rows", "rows_flat")

_BUILTINS = [
    TileSpec(
        ("SwitchTransformersSparseMLP", "NllbMoeSparseMLP", "GPTSanJapaneseSparseMLP"),
        family = "capacity-moe",
        refuse = "capacity-limited MoE (which tokens are dropped depends on how many share a call)",
    ),
    TileSpec(_has_seq_aux_gate, family = "seq-aux-moe", refuse = "sequence-level aux-loss gate (seq_aux)"),
    # Channel-first input ([B, C, H, W], flattened and transposed inside the forward): the last dim is not features.
    TileSpec(("SegformerMLP",), family = "channel-first", refuse = "channel-first input (features are not the last dim)"),
    TileSpec(
        (
            "Gemma3MultiModalProjector", "Mistral3MultiModalProjector", "AyaVisionMultiModalProjector",
            "Idefics3Connector", "SmolVLMConnector", "Idefics2Connector", "Qwen2VLPatchMerger",
            "Qwen2_5_VLPatchMerger", "Llama4VisionPixelShuffleMLP", "Mistral3PatchMerger",
        ),
        family = "vlm-projector",
        refuse = "sequence-mixing projector (pooling, pixel shuffle or patch merge)",
    ),
    # Token-local top-k MoE blocks. 4.x returns (hidden, router_logits [rows, E]); 5.x returns hidden only.
    TileSpec(
        (
            "Qwen2MoeSparseMoeBlock", "Qwen3MoeSparseMoeBlock", "Qwen3_5MoeSparseMoeBlock", "MixtralSparseMoeBlock",
            "OlmoeSparseMoeBlock", "Qwen3NextSparseMoeBlock", "Qwen3VLMoeTextSparseMoeBlock", "DeepseekV3MoE",
        ),
        output_contract = _ROUTER,
        family = "topk-moe",
    ),
    TileSpec("GptOssMLP", output_contract = _ROUTER, family = "gpt-oss"),
    TileSpec("Llama4TextMoe", output_contract = ("rows_flat", "rows_flat"), family = "llama4-moe"),
    TileSpec(("NemotronHMLP", "NemotronHMoE", "NemotronHMOE"), family = "nemotron-h"),
    TileSpec(
        (
            "LlavaMultiModalProjector", "LlavaNextMultiModalProjector", "LlavaOnevisionMultiModalProjector",
            "PaliGemmaMultiModalProjector", "Llama4MultiModalProjector",
        ),
        family = "vlm-projector",
    ),
]
_DENSE = TileSpec(_is_dense_mlp, family = "dense-mlp")


def lookup(module):
    for spec in _BUILTINS:
        try:
            if spec.matches(module):
                return spec
        except Exception:
            continue
    if _is_dense_mlp(module):
        mixer = _sequence_mixer(module)
        if mixer is not None:
            return TileSpec(_is_dense_mlp, family = "dense-mlp", refuse = f"sequence-mixing submodule {mixer}")
        return _DENSE
    return None


@dataclass(frozen = True)
class TilePlan:
    """mode: auto (budget from free memory; one tile when tiling would not pay), arctic (tile rows = hidden), rows
    (fixed), target (fixed GB budget; target_gb 0 means the free-memory budget, always tiled)."""
    mode: str = DEFAULT_MODE
    rows: int = 0
    target_gb: float = 0.0
    modules: tuple = ()
    padded_length: int = 128

    def spelling(self):
        if self.mode == "rows":
            s = f"rows:{self.rows}"
        elif self.mode == "target" and self.target_gb > 0:
            s = f"target:{self.target_gb:g}"
        else:
            s = self.mode
        if self.modules:
            s += (":" if ":" in s else "::") + ",".join(self.modules)
        return s


_OFF = ("", "0", "false", "off", "no", "none")


def is_off(value):
    """True for every spelling of "tiling off": None, False, 0, "", "0", "false", "off", "no", "none"."""
    if value is None or value is False:
        return True
    if value is True or isinstance(value, TilePlan):
        return False
    if isinstance(value, (int, float)):
        return value == 0
    return str(value).strip().lower() in _OFF


def parse_mode(value, padded_length = 128):
    """Modes True/1/arctic/auto/target[:GB]/rows:N, optional :patterns, off -> None; target without
    size uses half of free memory as budget, always; auto keeps one tile if tiling would not
    lower peak"""
    if isinstance(value, TilePlan):
        return value
    if is_off(value):
        return None
    if value is True:
        value = DEFAULT_MODE
    text = str(value).strip()
    parts = text.split(":")
    head = parts[0].strip().lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    modules = tuple(p.strip() for p in (parts[2] if len(parts) > 2 else "").split(",") if p.strip())
    if len(parts) > 3:
        raise ValueError(f"Unsloth: cannot parse tiled MLP mode {value!r}")
    rows, target_gb = 0, 0.0
    if head in ("1", "true", "on", "yes", "auto"):
        mode = "auto"
    elif head == "arctic":
        mode = "arctic"
    elif head == "target":
        mode = "target"
        if arg:
            try:
                target_gb = float(arg)
            except ValueError:
                raise ValueError(f"Unsloth: tiled MLP target:GB needs a number, got {arg!r}")
            if not target_gb > 0:
                raise ValueError(f"Unsloth: tiled MLP target:GB must be > 0, got {arg!r}")
    elif head == "rows":
        try:
            rows = int(arg)
        except ValueError:
            raise ValueError(f"Unsloth: tiled MLP rows:N needs an integer, got {arg!r}")
        if rows < 1:
            raise ValueError(f"Unsloth: tiled MLP rows:N must be >= 1, got {arg!r}")
        mode = "rows"
    else:
        raise ValueError(
            f"Unsloth: unknown tiled MLP mode {value!r}; use auto, arctic, rows:N or target:GB (optionally :modules)"
        )
    return TilePlan(mode = mode, rows = rows, target_gb = target_gb, modules = modules, padded_length = padded_length)


def _tile_rows(plan, hidden, intermediate, nbytes, budget_gb):
    if plan.mode == "rows":
        return plan.rows
    if plan.mode == "arctic":
        return max(1, int(hidden))
    gb = plan.target_gb if (plan.mode == "target" and plan.target_gb > 0) else budget_gb
    return _max_flat_qlen(
        hd = int(hidden), mlp_size = int(intermediate), nbytes = int(nbytes), target_gb = float(gb),
        padded_length = plan.padded_length,
    )


def _bucket(rows, tile_rows):
    # Power-of-two tile count: a compiled caller guards on the bucket, not the length.
    n = 1
    while n < _MAX_TILES and rows > tile_rows * n and n * 2 <= rows:
        n *= 2
    return n


def _int_attr(module, names):
    for name in names:
        v = getattr(module, name, None)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], int):
            return v[0]
    return None


def _infer_hidden(module):
    for m in module.modules():
        v = _int_attr(m, ("hidden_size", "hidden_dim", "in_features", "d_model", "embed_dim"))
        if v is not None:
            return v
        cfg = getattr(m, "config", None)
        if cfg is not None:
            v = _int_attr(cfg, ("hidden_size", "d_model"))
            if v is not None:
                return v
    return None


def _infer_intermediate(module, hidden):
    # TP MLP regions hold intermediate / tp columns per rank.
    v = module.__dict__.get("_unsloth_tp_local_width")
    if isinstance(v, int) and not isinstance(v, bool) and v > 0 and module.__dict__.get("_unsloth_tp_kind") == "mlp":
        return v
    v = _int_attr(module, ("intermediate_size", "moe_intermediate_size", "ffn_dim", "d_ff"))
    if v is None:
        cfg = getattr(module, "config", None)
        v = _int_attr(cfg, ("intermediate_size", "moe_intermediate_size")) if cfg is not None else None
    if v is None:
        outs = [m.out_features for m in module.modules() if isinstance(getattr(m, "out_features", None), int)]
        v = max(outs) if outs else None
    return v or 4 * (hidden or 1)


def _input_widths(module):
    # Every in_features under the module: PEFT expert LoRA wrappers register before the projection that reads x.
    widths = set()
    for m in module.modules():
        v = getattr(m, "in_features", None)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            widths.add(v)
    return frozenset(widths) or None


def _float_dtype(module):
    counts = {}
    for t in itertools.chain(module.parameters(), module.buffers()):
        if t.is_floating_point():
            counts[t.dtype] = counts.get(t.dtype, 0) + t.numel()
    return max(counts, key = counts.get) if counts else None


def _device(module):
    for t in itertools.chain(module.parameters(), module.buffers()):
        return t.device
    return None


_DROPOUT_TYPES = (getattr(torch.nn.modules.dropout, "_DropoutNd", torch.nn.Dropout),)
# Bumped when a submodule is added under a tiled module (PEFT lora_dropout after install).
_MODULE_TREE_VERSION = [0]
_TRACKED_MODULES = weakref.WeakValueDictionary()


def _bump_module_tree_version(module, name, submodule):
    if _TRACKED_MODULES.get(id(module)) is module:
        _MODULE_TREE_VERSION[0] += 1
    return None


torch.nn.modules.module.register_module_module_registration_hook(_bump_module_tree_version)


def needs_rng_state(module):
    if _is_compiling():
        # Weakrefs are unsupported under fullgraph=True; scan directly.
        return any(m.training and m.p > 0 for m in module.modules() if isinstance(m, _DROPOUT_TYPES))
    cached = module.__dict__.get("_unsloth_tiled_dropouts")
    if cached is None or cached[0] != _MODULE_TREE_VERSION[0] or cached[1] != id(module):
        modules = tuple(module.modules())
        _TRACKED_MODULES.update((id(m), m) for m in modules)
        dropouts = tuple(m for m in modules if isinstance(m, _DROPOUT_TYPES))
        cached = (_MODULE_TREE_VERSION[0], id(module), dropouts)
        module.__dict__["_unsloth_tiled_dropouts"] = cached
    for m in cached[2]:
        if m.training and m.p > 0:
            return True
    return False


_DETERMINISTIC_FAMILIES = frozenset({"dense-mlp", "topk-moe", "gpt-oss", "llama4-moe", "nemotron-h", "vlm-projector"})
# torch.nn classes that never draw random numbers (dropout is checked live; RReLU samples its slope in training).
_DETERMINISTIC_TORCH_NN = frozenset({
    "Module", "Linear", "Identity", "Bilinear", "LazyLinear", "Embedding", "EmbeddingBag",
    "ModuleList", "ModuleDict", "Sequential", "ParameterList", "ParameterDict", "Flatten", "Unflatten",
    "LayerNorm", "RMSNorm", "GroupNorm", "LocalResponseNorm",
    "ReLU", "ReLU6", "GELU", "SiLU", "Mish", "Tanh", "Sigmoid", "Hardtanh", "Hardswish", "Hardsigmoid", "ELU",
    "SELU", "CELU", "GLU", "LeakyReLU", "PReLU", "Softplus", "Softsign", "Softshrink", "Hardshrink", "Tanhshrink",
    "Threshold", "LogSigmoid", "Softmax", "Softmin", "LogSoftmax",
})
# Library code whose classes may skip the RNG replay: transformers' own models (not remote code, which loads as
# transformers_modules), PEFT, bitsandbytes layers and Unsloth. Anything else (remote or user code) replays.
_TRUSTED_LIBRARIES = ("transformers.", "peft.", "bitsandbytes.", "unsloth.", "unsloth_zoo.")
# PEFT's lora_dropout source names dropout but only draws through the live-checked submodule.
_DROPOUT_ONLY_MODULES = ("peft.", "unsloth.kernels.fast_lora", "bitsandbytes.")
_RANDOM_SOURCE = re.compile(
    r"dropout|rrelu|\brand|randn|randint|randperm|multinomial|normal_|uniform_|bernoulli|exponential_|poisson|"
    r"cauchy_|geometric_|log_normal_|jitter|noise|gumbel|torch\.empty_like\(.*\)\.\w+_\("
)
_SOURCE_VERDICT = {}


def _code_may_draw_random(fn):
    """True unless fn's source is readable and names no random op. Helpers are not followed, hence the trusted-class gate."""
    while isinstance(fn, functools.partial):
        fn = fn.func
    fn = getattr(fn, "__func__", fn)
    module_name = getattr(fn, "__module__", "") or ""
    if module_name.startswith(_DROPOUT_ONLY_MODULES):
        return False
    key = getattr(fn, "__code__", None) or fn
    try:
        hit = _SOURCE_VERDICT.get(key)
    except TypeError:
        hit = None
    if hit is not None:
        return hit
    try:
        import inspect
        verdict = bool(_RANDOM_SOURCE.search(inspect.getsource(fn)))
    except Exception:
        verdict = True
    try:
        _SOURCE_VERDICT[key] = verdict
    except TypeError:
        pass
    return verdict


def _class_is_trusted(m):
    cls = type(m)
    module_name = cls.__module__ or ""
    if module_name == "torch.nn" or module_name.startswith("torch.nn."):
        return cls.__name__ in _DETERMINISTIC_TORCH_NN or isinstance(m, _DROPOUT_TYPES)
    return module_name.startswith(_TRUSTED_LIBRARIES)


def _subtree_may_draw_random(module):
    for m in module.modules():
        if not _class_is_trusted(m):
            return True
        if isinstance(m, _DROPOUT_TYPES):
            continue
        d = m.__dict__
        candidates = [d.get("forward"), d.get("_unsloth_forward")]
        if not type(m).__module__.startswith("torch.nn"):
            candidates.append(type(m).forward)
        for fn in candidates:
            if fn is None or _is_ours(fn):
                continue
            if _code_may_draw_random(fn):
                return True
    return False


def needs_rng_replay(module, spec):
    """Off only when provably unnecessary; forced, opted-in and unknown classes always replay, in training and eval."""
    if needs_rng_state(module):
        return True
    if spec is None or spec.family not in _DETERMINISTIC_FAMILIES:
        return True
    cached = module.__dict__.get("_unsloth_tiled_random")
    if _is_compiling():
        # Tracing cannot inspect source: use the install-time verdict while it still matches this
        # module tree and inner forward, else replay; no id(module) guard, it recompiles every layer
        if cached is None or cached[0] != _MODULE_TREE_VERSION[0] or \
                cached[3] is not module.__dict__.get("_unsloth_forward"):
            return True
        return cached[2]
    return _random_verdict(module)[2]


def _random_verdict(module):
    inner = module.__dict__.get("_unsloth_forward")
    cached = module.__dict__.get("_unsloth_tiled_random")
    if cached is None or cached[0] != _MODULE_TREE_VERSION[0] or cached[1] != id(module) or \
            cached[3] is not inner:
        _TRACKED_MODULES.update((id(m), m) for m in module.modules())
        cached = (_MODULE_TREE_VERSION[0], id(module), _subtree_may_draw_random(module), inner)
        module.__dict__["_unsloth_tiled_random"] = cached
    return cached


class _TileState:
    def __init__(self, spec, plan, hidden, intermediate, nbytes, budget_gb):
        self.spec = spec
        self.plan = plan
        self.hidden = hidden
        self.intermediate = intermediate
        self.nbytes = nbytes
        self.budget_gb = budget_gb
        self.tile_rows = _tile_rows(plan, hidden, intermediate, nbytes, budget_gb) if hidden else None
        self.in_widths = None
        self.model_stats = None
        self.op_ok = False
        self.op_owner = None
        self.op_tensors = None
        self.float_attrs = ()

    def __getstate__(self):
        # Weakrefs do not pickle; an unpickled copy is not registered, so it takes the per-tile route.
        state = dict(self.__dict__)
        state["op_owner"] = None
        state["op_ok"] = False
        state["op_tensors"] = None
        return state


def _bind(module, fn):
    if fn is None:
        fn = type(module).forward
    if isinstance(fn, types.FunctionType):
        # functools.partial, not MethodType: Dynamo cannot build a bound method while tracing (fullgraph).
        return functools.partial(fn, module)
    return fn


def _adoptable(fn):
    """A plain function on the instance is already bound; wrap it so _bind does not pass the module again."""
    if isinstance(fn, types.FunctionType):
        return functools.partial(fn)
    return fn


def _inner_forward(module):
    return _bind(module, module.__dict__.get("_unsloth_forward"))


def _flat(o, contract):
    if o is None or contract != "rows":
        return o
    return o.reshape(-1, o.shape[-1])


def _unflat(o, contract, lead):
    if o is None or contract != "rows":
        return o
    return o.reshape(*lead, o.shape[-1])


def _tile_fn(module, feed_3d, contract, x_tile):
    rows = x_tile.shape[0]
    head = (1, rows) if feed_3d else (rows,)
    out = _inner_forward(module)(x_tile.reshape(*head, x_tile.shape[-1]))
    if torch.is_tensor(out):
        return _flat(out, contract[0])
    return tuple(_flat(o, contract[k] if k < len(contract) else "rows") for k, o in enumerate(out))


def _engine_contract(contract):
    return None if set(contract) <= {"rows", "rows_flat"} else contract


def _float_attrs(module):
    """(path, name, key) of each float attribute under module, or float value of a dict attribute (LoRA scaling)."""
    out = []
    for path, sub in module.named_modules():
        for name, value in vars(sub).items():
            if type(value) is float:
                out.append((path, name, None))
            elif type(value) is dict:
                out.extend((path, name, k) for k, v in value.items() if type(k) is str and type(v) is float)
    return tuple(out)
pass


def _realize_float_attrs(module, state):
    """With dynamic=True Dynamo makes float module attributes SymFloats; first read inside a checkpointed tile, it
    asserts (lift_tracked_freevar_to_input). Reading each once here puts it in the root graph. Names are collected at
    install so the trace does not walk (and guard on) every attribute; a stale path (PEFT wrapped a submodule after
    install) falls through base_layer, else is skipped."""
    for path, name, key in getattr(state, "float_attrs", ()):
        sub = module
        for part in (path.split(".") if path else []) + [name]:
            sub = _child(sub, part)
        if key is not None:
            sub = sub.get(key) if isinstance(sub, dict) else None
        if isinstance(sub, float):
            sub > 0
pass


# torch >= 2.8 makes a float attribute a SymFloat only when the compile can make it dynamic (dynamic=True, or
# dynamic=None once it changed). Before 2.8 any float that changed between calls becomes one, whatever `dynamic` is.
_TORCH_FLOAT_DYNAMIC_FOLLOWS_CONFIG = tuple(int(v) for v in re.findall(r"\d+", torch.__version__)[:2]) >= (2, 8)


@torch._dynamo.assume_constant_result
def _floats_may_be_symbolic():
    """Only grad-enabled tiles are checkpointed, and only a compile that can make floats dynamic creates SymFloats.
    Elsewhere reading every collected float would only add guards (dynamic=False recompiles on an unused one).
    Dynamo calls this at trace time and keeps the result as a constant: tracing the config reads instead adds
    dozens of guards per compiled block, and torch < 2.8 cannot trace them at all. Grad mode is guarded anyway, and
    a config change only matters once a float changes, which recompiles and asks again."""
    if not torch.is_grad_enabled():
        return False
    config = torch._dynamo.config
    if getattr(config, "specialize_float", False):
        return False
    # Dynamo specializes every float while Inductor cudagraphs are on.
    inductor_config = getattr(getattr(torch, "_inductor", None), "config", None)
    if getattr(getattr(inductor_config, "triton", None), "cudagraphs", False):
        return False
    if not _TORCH_FLOAT_DYNAMIC_FOLLOWS_CONFIG:
        return True
    return not (config.assume_static_by_default and not config.automatic_dynamic_shapes)
pass


def _child(obj, name):
    value = getattr(obj, name, None)
    return getattr(getattr(obj, "base_layer", None), name, None) if value is None else value
pass


def _tile_record_sinks(module):
    """Where a recorded submodule output of this call lands, as [(holder, key)] with holder[key] a list or tuple:
    transformers 5.x's active collector, transformers 4.x capture wrappers assigned to `module`'s submodules for this
    model call, and Unsloth's per-call router recorder hooks (gpt-oss) recording this thread."""
    from unsloth_zoo.block_swap_layer_major import _capture_collector, _capture_wrapper_vars
    sinks = []
    collected = _capture_collector()
    if collected:
        sinks.extend((collected, key) for key in collected)
    me = None
    for mod in module.modules():
        fn = mod.__dict__.get("forward")
        for _ in range(8):
            cv = _capture_wrapper_vars(fn) if fn is not None else None
            if cv is None:
                break
            sinks.append((cv["collected_outputs"], cv["key"]))
            fn = cv["orig_forward"]
        for hook in mod._forward_hooks.values():
            rec = getattr(hook, "_unsloth_router_recorder", None)
            if rec is not None and isinstance(rec[1], list):
                me = threading.get_ident() if me is None else me
                if rec[0] is None or rec[0] == me:
                    sinks.append(({"router_logits": rec[1]}, "router_logits"))
    seen, out = set(), []
    for holder, key in sinks:
        if (id(holder), key) not in seen:
            seen.add((id(holder), key))
            out.append((holder, key, len(holder.get(key, ()))))
    return out


def _join_tile_records(sinks, rows):
    """Output recording appends a submodule's output each time it runs, so a tiled MoE block's router added one
    [tile_rows, E] router_logits entry per tile instead of one [rows, E] per layer. Join each call's per-tile records
    back in row order (entries that do not split the call's rows are left as they are)."""
    for holder, key, start in sinks:
        records = holder.get(key, ())
        new = list(records[start:])
        if len(new) < 2 or not all(torch.is_tensor(t) and t.dim() == 2 for t in new):
            continue
        total = sum(t.shape[0] for t in new)
        per_tile = total // rows if total % rows == 0 else 0
        if not (per_tile and len(new) > per_tile and len(new) % per_tile == 0):
            continue
        joined = [torch.cat(new[j::per_tile]) for j in range(per_tile)]
        if isinstance(records, list):
            records[start:] = joined
        else:
            holder[key] = tuple(records[:start]) + tuple(joined)


def _run_tiled(module, state, x, n_tiles, compile_tile = False):
    contract = state.spec.output_contract
    if _is_compiling() and not compile_tile and _floats_may_be_symbolic():
        _realize_float_attrs(module, state)
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    fn = functools.partial(_tile_fn, module, x.dim() >= 3, tuple(contract))
    if compile_tile:
        fn = _sequence_tiling._compiled_tile_fn(fn)
    sinks = None if _is_compiling() else _tile_record_sinks(module)  # dynamo cannot trace ContextVar.get
    out = _sequence_tiling.tiled_call(
        fn, x2,
        n_tiles = n_tiles, needs_rng = needs_rng_replay(module, state.spec),
        output_contract = _engine_contract(contract),
    )
    if sinks:
        _join_tile_records(sinks, x2.shape[0])
    if torch.is_tensor(out):
        return _unflat(out, contract[0], lead)
    return tuple(_unflat(o, contract[k] if k < len(contract) else "rows", lead) for k, o in enumerate(out))


def _tiled_forward(self, *args, **kwargs):
    inner = _inner_forward(self)
    state = self.__dict__.get("_unsloth_tiling")
    if state is None or kwargs or len(args) != 1 or not torch.is_tensor(args[0]) or args[0].dim() < 2:
        return inner(*args, **kwargs)
    if _expert_parallel(self):  # tiles would mismatch across ranks' all_to_all
        return inner(*args)
    x = args[0]
    lead = x.shape[:-1]
    if state.in_widths is not None and x.shape[-1] not in state.in_widths:
        # Channel-first input: the rows of x are not tokens, so tiling them would change the output.
        return inner(*args)
    rows = math.prod(lead)
    tile_rows = state.tile_rows
    if tile_rows is None:
        tile_rows = _tile_rows(
            state.plan, x.shape[-1], state.intermediate or 4 * x.shape[-1], x.element_size(),
            state.budget_gb or 4.0,
        )
    n_tiles = _bucket(rows, tile_rows)
    if n_tiles <= 1:
        return inner(*args)
    if state.plan.mode == "auto" and not _auto_tiling_pays(state, rows, x.element_size(), n_tiles):
        return inner(*args)
    if _is_compiling():
        mode = _sequence_tiling._outside_graph_mode()
        if mode == "op":
            params = _op_params(self, state)
            device = x.device.type
            # The op's output is allocated like x: an autocast dtype other than x's would change the MLP's
            # output dtype (and double its bytes), so that case keeps the per-tile route.
            if params is not None and (
                not torch.is_autocast_enabled(device) or torch.get_autocast_dtype(device) == x.dtype
            ):
                return _run_tiled_op(state, x, params, n_tiles)
            mode = "compile_tile"
        if mode != "unroll":
            return _run_tiled_outside_graph(self, state, x, n_tiles, mode == "compile_tile")
    return _run_tiled(self, state, x, n_tiles)


_run_tiled_outside_graph = torch.compiler.disable(_run_tiled, recursive = True)


# Opaque tiled op: inside Unsloth's compiled block the whole tile loop is one graph node, so the block keeps one graph
# (no break, no resumed half) and Inductor cannot overlap tiles. Forward runs the tiles under no_grad and saves only
# x; backward recomputes one tile at a time and differentiates it (the arctic recipe). Dense MLPs with a single rows
# output, no RNG replay, plain (non-DTensor) trainable parameters and output width == input width only. It reads the
# MLP's weights from the live module when it runs, so the region must not update them in place around the call
# (Unsloth's decoder blocks never do).
_OP_MODULES = weakref.WeakSet()
_OP_BY_PTR = {}
_OP_VERSION = [0, -1]  # (modules attached, version _OP_BY_PTR was built at)
_OP_READY = [None]
# Forward returns a CPU token naming its module; backward resolves the module from it, since saved-tensor hooks
# (Unsloth's offload, save_on_cpu) may hand back the saved parameters in new storage.
_OP_TOKENS = {}
_OP_NEXT_TOKEN = [0]


def _op_token(module):
    token = module.__dict__.get("_unsloth_op_token")
    if token is None or _OP_TOKENS.get(token, lambda: None)() is not module:
        token = _OP_NEXT_TOKEN[0]
        _OP_NEXT_TOKEN[0] += 1
        _OP_TOKENS[token] = weakref.ref(module)
        module.__dict__["_unsloth_op_token"] = token
    return token


def _op_params(module, state):
    if not state.op_ok:
        return None
    owner = state.op_owner() if state.op_owner is not None else None
    if owner is not module:
        # A deepcopy of an installed module carries the state but was never registered with the op.
        return None
    refs = state.op_tensors
    current = list(itertools.chain(module.parameters(), module.buffers()))
    if refs is None or len(current) != len(refs) or any(t is not r() for t, r in zip(current, refs)):
        # A stateless call (torch.func.functional_call) or a reassigned weight put other tensors in place: the op
        # reads the live module's tensors at run time, after the swap is undone, so keep the per-tile route.
        return None
    if needs_rng_replay(module, state.spec):
        return None
    params = [p for p in module.parameters() if p.requires_grad]
    if not params:
        return None
    return params


def _op_eligible(module, spec, hidden):
    if spec is None or spec.family != "dense-mlp" or tuple(spec.output_contract) != ("rows",):
        return False
    if not hidden or _DTensor is not None and any(isinstance(p, _DTensor) for p in module.parameters()):
        return False
    if any(True for _ in module.buffers()):
        # The op's inputs are x and the trainable parameters: a buffer it reads from the live module has no tensor
        # dependency in the graph, so an in-place update (QAT observers, scales) could be ordered either side of it.
        return False
    # The op's output is shaped like its input; the last projection (last direct child with out_features: down_proj,
    # fc2, w2) must map back to the input width. Read statically: running the forward here would show in hooks.
    widths = [m.out_features for m in module.children() if isinstance(getattr(m, "out_features", None), int)]
    return bool(widths) and widths[-1] == hidden


def _op_module(params):
    """The tiled module whose trainable parameters are `params` (matched by storage: Inductor may pass aliases).
    Modules sharing all trainable parameters (tied MLPs) are interchangeable only when they are the same class."""
    key = (params[0].device, params[0].data_ptr())
    ref = _OP_BY_PTR.get(key)
    module = ref() if ref is not None else None
    if module is None or _OP_VERSION[1] != _OP_VERSION[0] or not _op_matches(module, params):
        _OP_BY_PTR.clear()
        _OP_VERSION[1] = _OP_VERSION[0]
        groups = {}
        for m in list(_OP_MODULES):
            own = [p for p in m.parameters() if p.requires_grad]
            if own:
                k = (own[0].device, own[0].data_ptr())
                groups.setdefault(k, []).append(m)
                _OP_BY_PTR.setdefault(k, weakref.ref(m))
        for k, members in groups.items():
            # Distinct MLPs sharing trainable parameters are never interchangeable (install keeps them off the op).
            if len(members) > 1:
                _OP_BY_PTR.pop(k, None)
        ref = _OP_BY_PTR.get(key)
        module = ref() if ref is not None else None
        if module is None or not _op_matches(module, params):
            raise RuntimeError(
                "Unsloth: tiled MLP op could not tell which module owns its parameters (several MLPs share their "
                "trainable parameters but not their other weights, or the compiled region updated them in place "
                "before the call); set UNSLOTH_TILED_COMPILE=compile_tile to tile them outside the block graph."
            )
    return module


def _op_uses_every_parameter(module, hidden):
    """One-row probe at install: the op returns a gradient tensor for every trainable parameter, so a parameter the
    forward never reaches would get zeros (still moving Adam's moments and weight decay) instead of None. Such a
    module keeps the per-tile route. A probe that cannot run declines the op too."""
    params = [p for p in module.parameters() if p.requires_grad]
    if not params:
        return True
    try:
        ref = params[0]
        x = torch.zeros(1, hidden, device = ref.device, dtype = ref.dtype if ref.is_floating_point() else None)
        with torch.enable_grad():
            # Fed as the op feeds its tiles (1, rows, hidden): Unsloth's fused LoRA MLP takes 3-D input only.
            y = _tile_fn(module, True, ("rows",), x)
            if not torch.is_tensor(y) or not y.requires_grad:
                return False
            grads = torch.autograd.grad(y.float().sum(), params, allow_unused = True)
        return all(g is not None for g in grads)
    except Exception:
        return False


def _op_matches(module, params):
    own = [p for p in module.parameters() if p.requires_grad]
    return len(own) == len(params) and all(
        a.data_ptr() == b.data_ptr() and a.shape == b.shape for a, b in zip(own, params)
    )


def _op_bounds(rows, n_tiles):
    chunk = (rows + n_tiles - 1) // n_tiles
    return [(s, min(chunk, rows - s)) for s in range(0, rows, chunk)]


_ENV_OP_TILE = "UNSLOTH_TILED_OP_TILE"


def _op_tile_body(module):
    """The tile body the op runs: eager by default, or one compiled frame per class (UNSLOTH_TILED_OP_TILE=compiled).
    Eager is the default because compiled tiles were no faster on GPU and sometimes used slightly more memory."""
    fn = functools.partial(_tile_fn, module, True, ("rows",))
    if os.environ.get(_ENV_OP_TILE, "eager").strip().lower() != "compiled":
        return fn
    return _sequence_tiling._compiled_tile_fn(fn)


def _op_autocast(x, amp):
    # Compiled graphs run with autocast off (casts are baked in); the tile body runs eager, so restore the caller's.
    # No cast cache: a weight cast cached by the no_grad forward would be reused by the backward's recompute and
    # cut the graph to the weight (zero gradient), the reason torch's checkpoint recomputes uncached too.
    if amp is None:
        return contextlib.nullcontext()
    return torch.autocast(x.device.type, dtype = amp, cache_enabled = False)


def _op_forward_impl(x, params, n_tiles, amp = None):
    out, _ = _op_forward_with_token(x, params, n_tiles, amp)
    return out


def _op_forward_with_token(x, params, n_tiles, amp = None):
    module = _op_module(params)
    body = _op_tile_body(module)
    out = torch.empty_like(x)
    with torch.no_grad(), _op_autocast(x, amp), _sequence_tiling._autograd_reenabled(), \
            _sequence_tiling._tile_gc_scope():
        for start, length in _op_bounds(x.shape[0], n_tiles):
            y = body(x.narrow(0, start, length))
            if y.shape != (length, x.shape[1]) or y.dtype != x.dtype:
                raise RuntimeError(
                    f"Unsloth: tiled MLP op expected a {length} x {x.shape[1]} {x.dtype} tile output, got "
                    f"{tuple(y.shape)} {y.dtype}; set "
                    f"UNSLOTH_TILED_COMPILE=compile_tile to tile this module outside the block graph."
                )
            out.narrow(0, start, length).copy_(y)
    return out, torch.tensor(_op_token(module), dtype = torch.int64)


def _op_proxies(module):
    """Detached leaves standing in for the trainable parameters during the recompute: hooks registered on the
    parameters (parameter.register_hook) then run once, on the gradient the op returns, not once per tile."""
    names = [n for n, p in module.named_parameters() if p.requires_grad]
    proxies = {n: p.detach().requires_grad_(True) for n, p in module.named_parameters() if p.requires_grad}
    try:
        from torch.nn.utils.stateless import _reparametrize_module
    except Exception:
        return [p for p in module.parameters() if p.requires_grad], contextlib.nullcontext()
    return [proxies[n] for n in names], _reparametrize_module(module, proxies)


_OP_LOCKS = weakref.WeakKeyDictionary()
_OP_LOCKS_GUARD = threading.Lock()


def _op_lock(module):
    with _OP_LOCKS_GUARD:
        lock = _OP_LOCKS.get(module)
        if lock is None:
            lock = _OP_LOCKS[module] = threading.Lock()
    return lock


def _op_backward_impl(x, grad, params, n_tiles, amp = None, token = None):
    ref = _OP_TOKENS.get(int(token)) if token is not None else None
    module = ref() if ref is not None else None
    if module is None:
        module = _op_module(params)
    # The recompute swaps the module's parameters for proxy leaves: one backward per module at a time.
    with _op_lock(module):
        return _op_backward_locked(module, x, grad, n_tiles, amp)


def _op_backward_locked(module, x, grad, n_tiles, amp):
    own, swapped = _op_proxies(module)
    body = _op_tile_body(module)
    dx = torch.empty_like(x)
    dparams = [None] * len(own)
    with torch.enable_grad(), _op_autocast(x, amp), _sequence_tiling._autograd_reenabled(), \
            _sequence_tiling._tile_gc_scope(), swapped:
        for start, length in _op_bounds(x.shape[0], n_tiles):
            # A fresh leaf per tile: a kernel writing dX into its input (fused LoRA MLP) writes into this copy.
            xt = x.narrow(0, start, length).detach().clone().requires_grad_(True)
            out = body(xt)
            g = grad.narrow(0, start, length)
            grads = torch.autograd.grad(out, [xt] + own, g.to(out.dtype), allow_unused = True)
            del out
            dx.narrow(0, start, length).copy_(grads[0])
            for k, g in enumerate(grads[1:]):
                if g is not None:
                    if dparams[k] is None:
                        # Laid out like the parameter (the fake kernel's promise): a mm backward can return a
                        # transposed gradient, which Inductor's stride assert rejects.
                        dparams[k] = torch.empty_like(own[k]).copy_(g)
                    else:
                        dparams[k].add_(g)
    if any(g is None for g in dparams):
        # The op must return a tensor per parameter, and a zero gradient still moves Adam's moments and weight
        # decay: route this module through the per-tile frames from the next trace on (they keep None).
        state = module.__dict__.get("_unsloth_tiling")
        if state is not None and state.op_ok:
            state.op_ok = False
            warnings.warn(
                f"Unsloth: tiled {type(module).__name__} has trainable parameters this forward does not use; "
                "it leaves the tiled op for the per-tile route (this step's unused gradients are zero).",
                stacklevel = 2,
            )
    return [dx] + [torch.zeros_like(p) if g is None else g for g, p in zip(dparams, own)]


def _op_ready():
    if _OP_READY[0] is None:
        _OP_READY[0] = _register_op()
    return _OP_READY[0]


def _register_op():
    global _tiled_rows_fwd
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None or not hasattr(torch._C, "_ForceDispatchKeyGuard"):
        return False
    try:
        fwd = custom_op("unsloth_zoo::tiled_rows_fwd", mutates_args = ())(_op_fwd_schema)
        bwd = custom_op("unsloth_zoo::tiled_rows_bwd", mutates_args = ())(_op_bwd_schema)
        fwd.register_fake(
            lambda x, params, n_tiles, amp: (torch.empty_like(x), torch.empty((), dtype = torch.int64, device = "cpu"))
        )
        bwd.register_fake(
            lambda x, grad, params, n_tiles, amp, token: [torch.empty_like(x)] + [torch.empty_like(p) for p in params]
        )

        def setup_context(ctx, inputs, output):
            x, params, n_tiles, amp = inputs
            ctx.n_tiles, ctx.amp = n_tiles, amp
            ctx.save_for_backward(x, output[1], *params)

        def backward(ctx, grad, _grad_token):
            x, token, *params = ctx.saved_tensors
            grads = bwd(x, grad.contiguous(), params, ctx.n_tiles, ctx.amp, token)
            return grads[0], list(grads[1:]), None, None

        fwd.register_autograd(backward, setup_context = setup_context)
    except Exception:
        return False
    _tiled_rows_fwd = fwd
    return True


def _op_fwd_schema(
    x: torch.Tensor, params: typing.List[torch.Tensor], n_tiles: int, amp: typing.Optional[torch.dtype],
) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    return _op_forward_with_token(x, params, n_tiles, amp)


def _op_bwd_schema(
    x: torch.Tensor, grad: torch.Tensor, params: typing.List[torch.Tensor], n_tiles: int,
    amp: typing.Optional[torch.dtype], token: torch.Tensor,
) -> typing.List[torch.Tensor]:
    return _op_backward_impl(x, grad, params, n_tiles, amp, token)


_tiled_rows_fwd = None


def _run_tiled_op(state, x, params, n_tiles):
    lead = x.shape[:-1]
    device = x.device.type
    amp = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else None
    y, _ = _tiled_rows_fwd(x.reshape(-1, x.shape[-1]).contiguous(), params, n_tiles, amp)
    return y.reshape(*lead, y.shape[-1])


AUTO_MIN_SAVING_MIB = 512
AUTO_MIN_SAVING_FRACTION = 0.10
_AUTO_DECLINED = set()


def estimate_tiling_gain(rows, hidden, intermediate, nbytes, n_tiles, param_bytes = 0, n_layers = 1):
    """(saving, peak) in bytes for one step, per decoder layer. Calibrated on G4: Qwen3-0.6B 1 x 16k, Qwen3-4B 4 x 8k."""
    mlp = 4 * rows * intermediate * nbytes
    other = 4 * rows * hidden * nbytes
    saving = max(0, mlp - max(other, mlp // max(1, n_tiles)))
    peak = param_bytes + n_layers * rows * hidden * nbytes + max(mlp, other)
    return saving, peak


def _auto_tiling_pays(state, rows, nbytes, n_tiles):
    param_bytes, n_layers = state.model_stats or (0, 1)
    intermediate = state.intermediate or 4 * (state.hidden or 1)
    saving, peak = estimate_tiling_gain(rows, state.hidden or 1, intermediate, nbytes, n_tiles, param_bytes, n_layers)
    pays = saving >= AUTO_MIN_SAVING_MIB * 2**20 and saving >= AUTO_MIN_SAVING_FRACTION * peak
    if not pays and not _is_compiling():
        key = (id(state.model_stats), int(rows))
        if key not in _AUTO_DECLINED and _is_rank0():
            _AUTO_DECLINED.add(key)
            print(
                f"Unsloth: Tiled MLP (auto) keeps one tile at {int(rows)} rows: estimated saving "
                f"{saving / 2**20:.0f} MiB of a ~{peak / 2**20:.0f} MiB step peak is too small to pay for the recompute.",
                flush = True,
            )
    return pays


_TILED_FORWARDS = {}


def _tiled_forward_for(cls):
    """_tiled_forward with its own code object per class: one shared function hits Dynamo's recompile limit."""
    fn = _TILED_FORWARDS.get(cls)
    if fn is None:
        code = _tiled_forward.__code__.replace(co_name = f"_tiled_forward_{len(_TILED_FORWARDS)}")
        fn = types.FunctionType(code, _tiled_forward.__globals__, code.co_name)
        fn._unsloth_tiled_forward = True
        _TILED_FORWARDS[cls] = fn
    return fn


_tiled_forward._unsloth_tiled_forward = True


def _is_ours(fn):
    return getattr(getattr(fn, "__func__", None), "_unsloth_tiled_forward", False)


def is_tiled(module):
    return _is_ours(module.__dict__.get("forward")) and "_unsloth_tiling" in module.__dict__


def tiled_modules(model):
    return [(n, m) for n, m in model.named_modules() if is_tiled(m)]


# Attributes other patches use to call "the forward before mine"; they must never point back at the tiled forward
# once it has adopted their forward as its inner one, or the two call each other forever.
_CHAIN_ATTRS = ("_orig_moe_forward", "_old_forward")


def _unchain(module, target):
    d = module.__dict__
    for attr in _CHAIN_ATTRS:
        if _is_ours(d.get(attr)):
            d[attr] = target


def _budget(device, cache):
    key = str(device)
    if key not in cache:
        try:
            cache[key] = float(_default_target_gb(device))
        except Exception:
            cache[key] = 4.0
    return cache[key]


def _attach(module, spec, plan, budget_cache):
    d = module.__dict__
    current = d.get("forward")
    if not _is_ours(current):
        if current is not None:
            prior = d.get("_unsloth_forward")
            d["_unsloth_forward"] = _adoptable(current)
            _unchain(module, _bind(module, prior))
        elif "_unsloth_forward" not in d:
            d["_unsloth_forward"] = type(module).forward
        d["forward"] = MethodType(_tiled_forward_for(type(module)), module)
    hidden = _infer_hidden(module)
    dtype = _float_dtype(module)
    nbytes = torch.empty((), dtype = dtype).element_size() if dtype is not None else 2
    free_budget = plan.mode == "auto" or (plan.mode == "target" and not plan.target_gb > 0)
    budget = _budget(_device(module), budget_cache) if free_budget else 0.0
    state = d["_unsloth_tiling"] = _TileState(spec, plan, hidden, _infer_intermediate(module, hidden), nbytes, budget)
    state.in_widths = _input_widths(module)
    state.float_attrs = _float_attrs(module)
    _random_verdict(module)
    state.op_ok = _op_eligible(module, spec, hidden) and _op_ready() and _op_uses_every_parameter(module, hidden)
    if state.op_ok:
        own = [p for p in module.parameters() if p.requires_grad]
        key = (own[0].device, own[0].data_ptr()) if own else None
        for other in list(_OP_MODULES):
            mine = [p for p in other.parameters() if p.requires_grad]
            if mine and other is not module and (mine[0].device, mine[0].data_ptr()) == key:
                # Distinct MLPs sharing trainable parameters: the op finds its module by those parameters and
                # could run the other one's forward (other weights, or other settings on shared tensors).
                state.op_ok = False
                other.__dict__["_unsloth_tiling"].op_ok = False
        if state.op_ok:
            state.op_owner = weakref.ref(module)
            state.op_tensors = tuple(weakref.ref(t) for t in itertools.chain(module.parameters(), module.buffers()))
            _OP_MODULES.add(module)
            _OP_VERSION[0] += 1


def _detach(module):
    d = module.__dict__
    if module in _OP_MODULES:
        _OP_MODULES.discard(module)
        _OP_VERSION[0] += 1
    inner = d.pop("_unsloth_forward", None)
    d.pop("_unsloth_tiling", None)
    d.pop("_unsloth_tiled_random", None)
    restored = None
    if _is_ours(d.get("forward")):
        del d["forward"]
        if inner is not None and inner is not getattr(type(module), "forward", None):
            restored = d["forward"] = _bind(module, inner)
    _unchain(module, restored or _bind(module, inner))


_SELF_CHECK = weakref.WeakKeyDictionary()
_MISSING = object()


def _compare(want, got, dtype):
    tol = 1e-4 if dtype in (torch.float32, torch.float64, None) else 3e-2
    if want is None or got is None:
        return None if want is got else "output structure changed"
    if torch.is_tensor(want) != torch.is_tensor(got):
        return "output structure changed"
    if not torch.is_tensor(want):
        if not isinstance(want, tuple) or len(want) != len(got):
            return "output structure changed"
        for a, b in zip(want, got):
            msg = _compare(a, b, dtype)
            if msg:
                return msg
        return None
    if want.shape != got.shape:
        return f"shape {tuple(got.shape)} != {tuple(want.shape)}"
    if not torch.allclose(want.float(), got.float(), rtol = tol, atol = tol):
        return f"max diff {(want.float() - got.float()).abs().max().item():.3g}"
    return None


def _contract_for(out, lead):
    def one(o):
        if o is None:
            return "rows"
        if not torch.is_tensor(o) or o.dim() == 0:
            return "refuse"
        if tuple(o.shape[:len(lead)]) == tuple(lead):
            return "rows"
        if o.shape[0] == math.prod(lead):
            return "rows_flat"
        return "refuse"
    if torch.is_tensor(out):
        return (one(out),)
    if isinstance(out, tuple):
        return tuple(one(o) for o in out)
    return ("refuse",)


def _probed_forward(module):
    d = module.__dict__
    current = d.get("forward")
    if current is not None and not _is_ours(current):
        return current
    return d.get("_unsloth_forward")


def _compare_tiled(module, spec, inner, x, hidden, n_tiles, dtype):
    with torch.no_grad():
        want = inner(x)
        if spec is None:
            spec = TileSpec(type(module).__name__, output_contract = _contract_for(want, x.shape[:-1]), family = "opt-in")
        if spec.refuse:
            return spec, f"self-check: {spec.refuse}"
        state = _TileState(spec, TilePlan(mode = "rows", rows = 1), hidden, hidden, 2, 0.0)
        got = _run_tiled(module, state, x, n_tiles)
    msg = _compare(want, got, dtype)
    return spec, (None if msg is None else f"self-check failed: tiled != untiled ({msg})")


def _self_check(module, spec, n_tiles = 3):
    """Tiled == untiled on a small row block, in eval and training; returns (spec or None, reason)."""
    # Per instance and forward: instances can differ in config, and a later wrapper or kernel changes the forward.
    probed = _probed_forward(module)
    cached = _SELF_CHECK.get(module)
    if cached is not None and cached[0] is probed:
        return cached[1]
    result = (None, "self-check could not run")
    hidden = _infer_hidden(module)
    device = _device(module)
    dtype = _float_dtype(module) or torch.float32
    if hidden is None:
        result = (None, "self-check: cannot infer the input width")
    elif device is None or device.type == "meta":
        result = (None, "self-check: weights are not materialised")
    else:
        flags = [(m, m.training) for m in module.modules()]
        buffers = [(b, b.detach().clone()) for b in module.buffers()]
        d = module.__dict__
        current = d.get("forward")
        slot_was = d.get("_unsloth_forward", _MISSING)
        try:
            g = torch.Generator().manual_seed(1234)
            x = torch.randn(2, 7, hidden, generator = g).to(device = device, dtype = dtype)
            if current is not None and not _is_ours(current):
                d["_unsloth_forward"] = _adoptable(current)
            inner = _inner_forward(module)
            module.eval()
            spec, msg = _compare_tiled(module, spec, inner, x, hidden, n_tiles, dtype)
            if msg is None:
                module.train()
                for m in module.modules():
                    if isinstance(m, _DROPOUT_TYPES):
                        m.eval()
                spec, msg = _compare_tiled(module, spec, inner, x, hidden, n_tiles, dtype)
                if msg is not None and not msg.startswith("self-check: "):
                    msg += " in training mode"
            result = (spec, "") if msg is None else (None, msg)
        except Exception as e:
            result = (None, f"self-check raised {type(e).__name__}: {str(e)[:120]}")
        finally:
            for m, t in flags:
                m.training = t
            with torch.no_grad():
                for b, saved in buffers:
                    b.copy_(saved)
            if current is not None and not _is_ours(current):
                if slot_was is _MISSING:
                    d.pop("_unsloth_forward", None)
                else:
                    d["_unsloth_forward"] = slot_was
    _SELF_CHECK[module] = (probed, result)
    return result


def _matches(name, cls_name, patterns):
    low, cls_low = name.lower(), cls_name.lower()
    for p in patterns:
        p = p.lower().lstrip("!")
        if any(c in p for c in "*?["):
            if fnmatch(low, p) or fnmatch(cls_low, p):
                return True
        elif low.endswith(p) or cls_low == p:
            return True
    return False


def _env_patterns():
    return tuple(p.strip() for p in os.environ.get(_ENV_MODULES, "").split(",") if p.strip())


@dataclass
class TilingReport:
    plan: object = None
    tiled: list = field(default_factory = list)
    skipped: list = field(default_factory = list)

    @staticmethod
    def _counts(rows, key):
        counts = {}
        for row in rows:
            k = key(row)
            counts[k] = counts.get(k, 0) + 1
        return counts

    def line(self):
        mode = self.plan.spelling() if self.plan is not None else "off"
        skipped = self._counts(self.skipped, lambda r: (r[1], r[2]))
        skip_txt = "; ".join(f"{c} x{n}: {reason}" for (c, reason), n in skipped.items())
        if not self.tiled:
            text = f"Unsloth: Tiled MLP ({mode}) found no eligible modules in this model"
            return text + (f"; skipped {len(self.skipped)} [{skip_txt}]" if skipped else "")
        tiled = self._counts(self.tiled, lambda r: r[1])
        text = f"Unsloth: Tiled MLP ({mode}) on {len(self.tiled)} modules [" + \
            ", ".join(f"{c} x{n}" for c, n in tiled.items()) + "]"
        return text + (f"; skipped {len(self.skipped)} [{skip_txt}]" if skipped else "")

    def __str__(self):
        return self.line()


def _is_rank0():
    for var in ("RANK", "LOCAL_RANK"):
        if os.environ.get(var, "0") not in ("0", ""):
            return False
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except Exception:
        pass
    return True


try:
    from torch.distributed.tensor import DTensor as _DTensor
except Exception:
    try:
        from torch.distributed._tensor import DTensor as _DTensor
    except Exception:
        _DTensor = None

_TP_MESH_NAMES = ("tp", "tensor", "model")


def _tensor_parallel(module):
    """True for a tensor-parallel DTensor parameter; FSDP2 meshes (dp / dp_shard / dp_replicate, Shard(0)) are not TP."""
    if _DTensor is None:
        return False
    for p in module.parameters():
        if not isinstance(p, _DTensor):
            continue
        names = getattr(p.device_mesh, "mesh_dim_names", None)
        if names:
            if any(any(t in str(n).lower() for t in _TP_MESH_NAMES) for n in names):
                return True
            continue
        placements = tuple(p.placements)
        if not all(getattr(pl, "is_shard", lambda *a: False)(0) for pl in placements):
            return True
    return False


def _foreign_hook(hooks):
    for hook in hooks.values():
        fn = getattr(hook, "func", hook)
        if not str(getattr(fn, "__module__", "") or "").startswith("unsloth"):
            return True
    return False


def _tp_region(module):
    """Unsloth TP MLP region (copy/reduce hooks wrap the tile loop); a foreign submodule hook would run per tile."""
    d = module.__dict__
    if d.get("_unsloth_tp_kind") != "mlp" or d.get("_unsloth_tp_group") is None:
        return False
    names = {getattr(getattr(h, "func", h), "__name__", "") for h in module._forward_pre_hooks.values()}
    if "_region_pre_hook" not in names:
        return False
    for sub in module.modules():
        if sub is module:
            continue
        if _foreign_hook(sub._forward_pre_hooks) or _foreign_hook(sub._forward_hooks):
            return False
    return True


_EP_ATTR = "_unsloth_ep"  # set by unsloth models/ep_native.py


def _expert_parallel(module):
    """Ranks' row counts differ, so per-tile all_to_all calls would not line up."""
    return any(getattr(p, _EP_ATTR, None) is not None for p in module.parameters())


def _select(model, plan, extra, force):
    out = []
    claimed = []
    for name, module in model.named_modules():
        if any(name.startswith(prefix) for prefix in claimed):
            continue
        cls_name = type(module).__name__
        if plan.modules and not _matches(name, cls_name, plan.modules):
            continue
        forced = bool(force) and _matches(name, cls_name, force)
        spec = lookup(module)
        opted = bool(plan.modules) or (bool(extra) and _matches(name, cls_name, extra))
        if (spec is not None or opted or forced) and _expert_parallel(module):
            out.append((name, module, None, "expert parallel (each tile would be its own all_to_all)"))
            claimed.append(name + "." if name else "")
            continue
        if spec is None and not (opted or forced):
            if name.lower().endswith(_OLD_SUFFIXES) and _sequence_mixer(module) is None:
                out.append((name, module, None, f"unknown class, opt in with {_ENV_MODULES}"))
                claimed.append(name + "." if name else "")
            continue
        claimed.append(name + "." if name else "")
        if forced:
            out.append((name, module, spec if spec is not None and not spec.refuse else
                        TileSpec(cls_name, family = "forced"), ""))
            continue
        if spec is not None and spec.refuse:
            out.append((name, module, None, spec.refuse))
            continue
        tp_env = os.environ.get(_ENV_TP, "").strip()
        if tp_env != "1" and _tensor_parallel(module):
            if tp_env == "0" and _tp_region(module):
                out.append((name, module, None, f"tensor parallel ({_ENV_TP}=0)"))
                continue
            if not _tp_region(module):
                out.append((name, module, None, f"tensor parallel (set {_ENV_TP}=1 to tile anyway)"))
                continue
        if spec is None:
            mixer = _sequence_mixer(module)
            if mixer is not None:
                out.append((name, module, None, f"sequence-mixing submodule {mixer}"))
                continue
            spec, reason = _self_check(module, None)
            out.append((name, module, spec, reason))
            continue
        out.append((name, module, spec, ""))
    return out


def install(model, mode = DEFAULT_MODE, modules = None, *, force = None, verbose = True):
    """Tile every eligible module of `model`; idempotent. `force` patterns skip the refusal and the self-check."""
    plan = parse_mode(mode)
    if plan is None:
        uninstall(model)
        return TilingReport(plan = None)
    if modules:
        modules = (modules,) if isinstance(modules, str) else tuple(modules)
        plan = replace(plan, modules = tuple(modules))
    force = tuple(p.lstrip("!") for p in (force or ()))
    force += tuple(p[1:] for p in plan.modules + _env_patterns() if p.startswith("!"))
    extra = _env_patterns()
    report = TilingReport(plan = plan)
    budget_cache = {}
    keep = set()
    for name, module, spec, reason in _select(model, plan, extra, force):
        if spec is None:
            report.skipped.append((name, type(module).__name__, reason))
            continue
        _attach(module, spec, plan, budget_cache)
        keep.add(id(module))
        report.tiled.append((name, type(module).__name__, spec.family))
    if report.tiled:
        stats = (sum(p.numel() * p.element_size() for p in model.parameters()), len(report.tiled))
        for _, module in model.named_modules():
            st = module.__dict__.get("_unsloth_tiling") if id(module) in keep else None
            if st is not None:
                st.model_stats = stats
    for _, module in model.named_modules():
        # "_unsloth_tiling" too: a wrapper installed after tiling (accelerate) hides the tiled forward from is_tiled.
        if id(module) not in keep and (is_tiled(module) or "_unsloth_tiling" in module.__dict__):
            if _expert_parallel(module) and not is_tiled(module):
                # EP wrapped the tiled forward; detaching would drop it from the chain.
                continue
            _detach(module)
    previous = model.__dict__.get("_unsloth_tiling_report")
    model.__dict__["_unsloth_tiling_plan"] = (plan, force)
    model.__dict__["_unsloth_tiling_report"] = report.line()
    if verbose and _is_rank0() and previous != report.line():
        print(report.line(), flush = True)
    return report


def install_module(module, mode = DEFAULT_MODE, spec = None):
    """Tile one module regardless of the registry's verdict (the caller vouches for it)."""
    plan = parse_mode(mode)
    if plan is None:
        _detach(module)
        return module
    if spec is None:
        spec = lookup(module)
        if spec is None or spec.refuse:
            spec = TileSpec(type(module).__name__, family = "forced")
    _attach(module, spec, plan, {})
    return module


def uninstall(model):
    """Restore every tiled module's forward; returns how many were restored."""
    n = 0
    for _, module in list(model.named_modules()):
        if is_tiled(module) or "_unsloth_tiling" in module.__dict__:
            _detach(module)
            n += 1
    for _, module in model.named_modules():
        module.__dict__.pop("_unsloth_tiling_plan", None)
        module.__dict__.pop("_unsloth_tiling_report", None)
    return n


def revalidate(model, verbose = True):
    """Re-run `install` with the plan the model was tiled with (modules added since, e.g. by PEFT, are covered).
    Returns the report, or None when the model was never tiled."""
    if model is None or not hasattr(model, "named_modules"):
        return None
    for _, module in model.named_modules():
        stored = module.__dict__.get("_unsloth_tiling_plan")
        if stored is not None:
            plan, force = stored
            return install(module, plan, force = force, verbose = verbose)
    return None
