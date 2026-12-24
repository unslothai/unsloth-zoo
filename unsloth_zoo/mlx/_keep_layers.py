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

"""How many language layers a checkpointed training step can leave uncheckpointed in the memory that is free."""

import os
import warnings
from collections.abc import Mapping

import mlx.core as mx
from mlx.utils import tree_flatten


_LIMIT_SHARE = 0.8  # of the trainer's memory limit
_FREE_SHARE = 0.6  # of what macOS can hand out without compressing, when the run starts
_MIN_STEPS = 12  # fewer remaining micro-steps do not pay for compiling the step again
_MAX_CHANGES = 3  # per batch shape
_HEAD_BYTES = 1.25e9  # what the head's chunks add; 0.5 to 1.1 GB measured
_DENSE_MODEL_TYPES = frozenset(("llama", "mistral", "qwen2", "qwen3", "gemma2", "gemma3_text", "phi3", "granite", "smollm3"))
_FUSED_WIDTH = 2047  # attention stores its scores below this many queries only


def keep_layers_setting():
    """UNSLOTH_GC_KEEP_LAYERS as on CUDA: a layer count, "max", or "auto", the default."""
    value = os.environ.get("UNSLOTH_GC_KEEP_LAYERS", "").strip().lower()
    if value in ("", "auto", "max"):
        return value or "auto"
    try:
        return max(0, int(value))
    except ValueError:
        warnings.warn(f"Unsloth: UNSLOTH_GC_KEEP_LAYERS={value!r} is not a layer count, max or auto; ignored.")
        return "auto"


def memory_budget(memory_limit):
    """Bytes a step may peak at, or None where they cannot be read."""
    if not mx.metal.is_available():
        return None
    from ._memory import _available
    if not memory_limit:
        memory_limit = 0.85 * mx.device_info(mx.gpu)["max_recommended_working_set_size"]
    held = mx.get_active_memory() + mx.get_cache_memory()
    return min(_LIMIT_SHARE * memory_limit, held + _FREE_SHARE * max(0, _available()))


def batch_shape(batch):
    """(rows, width, media elements) of a training batch."""
    parts = [batch] if isinstance(batch, Mapping) else batch
    ids = parts[0]["input_ids"] if isinstance(parts[0], Mapping) else parts[0]
    # A shared prompt carries a preference or GRPO batch's images in a later part.
    media = sum(value.size for part in parts if isinstance(part, Mapping) for _, value in tree_flatten(dict(part))
                if isinstance(value, mx.array) and value.ndim > 1 and value.size > 4 * ids.size)
    return (*ids.shape[:2], media)


class _Peak:
    """The peak of one step. MLX has a single peak counter, so while a run resets it for every step, mx.get_peak_memory
    and mx.reset_peak_memory keep answering as if it had not."""

    def __init__(self):
        self.before = 0

    def restart(self):
        self.before = max(self.before, _get_peak_memory())
        _reset_peak_memory()
        if mx.get_peak_memory is not self.get:
            mx.get_peak_memory, mx.reset_peak_memory = self.get, self.reset

    def get(self):
        return max(self.before, _get_peak_memory())

    def reset(self):
        self.before = 0
        _reset_peak_memory()


_get_peak_memory, _reset_peak_memory = mx.get_peak_memory, mx.reset_peak_memory
_PEAK = _Peak()
_PEAK.get, _PEAK.reset = _PEAK.get, _PEAK.reset  # one object each, so restart can tell it is installed


def layer_sizes(config):
    """(hidden size, heads, query width, key/value width, bytes the MLP holds per token) of a dense text model, or None: the layers of other
    models (experts, linear attention, a vision tower beside them) are measured, not estimated."""
    config = dict(config or {})
    if any(config.get(name) for name in ("text_config", "vision_config", "num_experts", "num_local_experts",
                                         "n_routed_experts", "audio_config")):
        return None
    if config.get("model_type") not in _DENSE_MODEL_TYPES:
        return None
    try:
        hidden, heads, inner = (int(config[name]) for name in ("hidden_size", "num_attention_heads", "intermediate_size"))
        head = int(config.get("head_dim") or hidden // heads)
        held = 22 if config["model_type"].startswith("gemma") else 12  # Gemma's tanh GELU keeps more steps than SiLU
        return hidden, heads, heads * head, int(config.get("num_key_value_heads") or heads) * head, held * inner
    except (KeyError, TypeError, ValueError):
        return None


def trained_bytes(model):
    """Gradients, two of them while accumulating, and fp32 Adam moments."""
    return sum(p.size * (2 * p.itemsize + 8) for _, p in tree_flatten(model.trainable_parameters()))


def computes_in_fp32(layer):
    """The estimate counts bf16 projections; fp32 norms and LoRA weights do not change them."""
    return any(p.dtype == mx.float32 and p.ndim > 1 and "lora" not in name for name, p in tree_flatten(layer.parameters()))


class KeepLayers:
    """Picks how many layers keep their activations, for each batch shape, before the step that compiles it.

    A step peaks at most at `active + rest + kept * layer`: `layer` is what one kept layer holds until its backward and
    `rest` what a fully checkpointed step adds. A dense text model's sizes give a first estimate of both; other models
    checkpoint every layer in their first step, whose backward recomputes one, so `layer <= rest`. Each step's peak then
    corrects them: one that kept k layers held them all at once, so `layer <= (peak - active) / k`, and one above its
    bound raises both.
    """

    def __init__(self, num_layers, setting="auto", budget=None, heads=None, sizes=None, trained=0):
        self.sizes, self.trained = sizes, trained
        self.num_layers, self.heads, self.fixed = num_layers, heads, None
        if setting != "auto":
            self.fixed = num_layers if setting == "max" else min(setting, num_layers)
        elif budget is None:
            self.fixed = 0
        self.budget = budget
        self.rest = self.layer = self.seen = self.active = None  # the bounds, and the largest batch shape they hold for
        self.kept, self.changes, self.announced = {}, {}, False

    def _estimate(self, shape):
        hidden, heads, query, key_value, inner = self.sizes
        # fp32 norms and rotated queries / keys, bf16 projections and MLP products, and stored scores of short rows:
        # 1.0 to 2.3 times what Llama, Qwen3 and Gemma 3 layers held on an M1.
        per_token = 4 * (4 * hidden + query + 2 * key_value) + 2 * (4 * hidden + 3 * query + 2 * key_value) + inner
        if shape[1] < _FUSED_WIDTH:
            per_token += 4 * heads * shape[1]
        tokens = shape[0] * shape[1]
        self.layer = tokens * per_token
        self.rest = _HEAD_BYTES + self.trained + self.layer + 2 * tokens * hidden * self.num_layers
        self.seen = shape

    def _layer_at(self, value, seen, shape):
        """An upper bound for batch `shape` of a layer's bound for `seen`: activations grow with the tokens, attention
        scores, at most two fp32 values per query and key, also with the width."""
        ratio = shape[0] * shape[1] / (seen[0] * seen[1])
        scores = lambda rows, width: float("inf") if self.heads is None else 8 * self.heads * rows * width ** 2  # noqa: E731
        if shape[1] > seen[1]:
            return ratio * (value + min(value, scores(*seen[:2])) * (shape[1] / seen[1] - 1))
        if seen[1] >= _FUSED_WIDTH > shape[1]:
            return min(value * ratio + scores(*shape[:2]), value * max(ratio, 1.0))
        return value * ratio

    def _rest_at(self, value, seen, shape):
        """The same for `rest`: the head's chunks do not shrink, and a vision tower grows with its input."""
        media = float("inf") if shape[2] and not seen[2] else shape[2] / max(seen[2], 1)
        return max(value, self._layer_at(value, seen, shape), value * media)

    def choose(self, shape, remaining):
        """Layers to keep in the next step on `shape`, with `remaining` micro-steps left to run."""
        if self.fixed is not None:
            return self.fixed
        _PEAK.restart()
        self.active = mx.get_active_memory()
        current = self.kept.get(shape)
        if self.rest is None and self.sizes is not None and not shape[2]:
            self._estimate(shape)
        if self.rest is None or (current is None and remaining < _MIN_STEPS):
            return self.kept.setdefault(shape, 0)
        layer = max(1.0, self._layer_at(self.layer, self.seen, shape))
        room = max(0.0, self.budget - self.active - self._rest_at(self.rest, self.seen, shape))
        fits = min(self.num_layers, int(room / layer))
        # Fewer only once memory went elsewhere, more only when it pays for compiling this shape again.
        if current is None or current * layer > room + 0.1 * self.budget or (
            fits - current >= max(1, self.num_layers // 8)
            and remaining >= _MIN_STEPS and self.changes[shape] < _MAX_CHANGES
        ):
            self.changes[shape] = self.changes.get(shape, -1) + 1
            self.kept[shape] = fits
        return self.kept[shape]

    def observe(self, shape):
        """Take in the finished step on `shape`, the one `choose` was last asked for."""
        if self.fixed is not None:
            return
        added = max(1, _get_peak_memory() - self.active)
        self.changes.setdefault(shape, 0)
        if self.rest is None:
            self.rest, self.layer, self.seen = added, added, shape
            return
        rest, kept = self._rest_at(self.rest, self.seen, shape), self.kept[shape]
        short = added / (rest + kept * self._layer_at(self.layer, self.seen, shape))
        if short > 1:
            self.rest, self.layer, rest = self.rest * short, self.layer * short, rest * short
        rest = min(added, rest)
        layer = min(added / max(kept, 1), self._layer_at(self.layer, self.seen, shape))
        if shape[0] * shape[1] >= self.seen[0] * self.seen[1] and shape[2] >= self.seen[2]:
            self.rest, self.layer, self.seen = rest, layer, shape
        else:
            self.layer = min(self.layer, self._layer_at(layer, shape, self.seen))
