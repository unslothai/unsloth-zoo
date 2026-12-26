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

import os
import warnings
from collections.abc import Mapping

import mlx.core as mx
from mlx.utils import tree_flatten


_LIMIT_SHARE = 0.8
_FREE_SHARE = 0.6
_MIN_STEPS = 12
_MAX_CHANGES = 3
_HEAD_BYTES = 1.25e9  # what the head's chunks add; 0.5 to 1.1 GB measured
_DENSE_MODEL_TYPES = frozenset(("llama", "mistral", "qwen2", "qwen3", "gemma2", "gemma3_text", "phi3", "granite", "smollm3"))
_FUSED_WIDTH = 2048  # narrower batches always store their attention scores; wider ones may not


def keep_layers_setting():
    value = os.environ.get("UNSLOTH_GC_KEEP_LAYERS", "").strip().lower()
    if value in ("", "auto", "max"):
        return value or "auto"
    try:
        return max(0, int(value))
    except ValueError:
        warnings.warn(f"Unsloth: UNSLOTH_GC_KEEP_LAYERS={value!r} is not a layer count, max or auto; ignored.")
        return "auto"


def memory_budget(memory_limit):
    if not mx.metal.is_available():
        return None
    from ._memory import _available
    if not memory_limit:
        memory_limit = 0.85 * mx.device_info(mx.gpu)["max_recommended_working_set_size"]
    held = mx.get_active_memory() + mx.get_cache_memory()
    return min(_LIMIT_SHARE * memory_limit, held + _FREE_SHARE * max(0, _available()))


def batch_shape(batch):
    parts = [batch] if isinstance(batch, Mapping) else batch
    ids = parts[0]["input_ids"] if isinstance(parts[0], Mapping) else parts[0]
    # Preference and GRPO batches carry images in later parts.
    media = sum(value.size for part in parts if isinstance(part, Mapping) for _, value in tree_flatten(dict(part))
                if isinstance(value, mx.array) and value.ndim > 1 and value.size > 4 * ids.size)
    return (*ids.shape[:2], media)


def shared_prompt_ratio(batch):
    """Tokens of the whole batch over those that run when its last part is a prompt the rows share."""
    if isinstance(batch, Mapping):
        return 1.0
    ids, prefix = (part["input_ids"] if isinstance(part, Mapping) else part for part in (batch[0], batch[-1]))
    if not isinstance(prefix, mx.array) or prefix.ndim != 2 or prefix.shape[0] >= ids.shape[0]:
        return 1.0
    return ids.size / (ids.size - (ids.shape[0] - prefix.shape[0]) * prefix.shape[1])


class _Peak:
    """MLX has one peak counter: restart() clears it per step, `before` keeps earlier peaks for mx.get_peak_memory."""

    def __init__(self):
        self.before = self.marked = 0

    def restart(self):
        self.before = max(self.before, _get_peak_memory())
        self.marked = max(self.marked, _get_peak_memory())
        _reset_peak_memory()
        if mx.get_peak_memory is not self.get:
            mx.get_peak_memory, mx.reset_peak_memory = self.get, self.reset

    def mark(self):
        self.restart()
        self.marked = 0

    def since_mark(self):
        return max(self.marked, _get_peak_memory())

    def get(self):
        return max(self.before, _get_peak_memory())

    def reset(self):
        self.before = 0
        _reset_peak_memory()


_get_peak_memory, _reset_peak_memory = mx.get_peak_memory, mx.reset_peak_memory
_PEAK = _Peak()
_PEAK.get, _PEAK.reset = _PEAK.get, _PEAK.reset  # one bound object each; restart() tests identity


def layer_sizes(config):
    config = dict(config or {})
    if any(config.get(name) for name in ("text_config", "vision_config", "num_experts", "num_local_experts",
                                         "n_routed_experts", "audio_config")):
        return None
    if config.get("model_type") not in _DENSE_MODEL_TYPES:
        return None
    try:
        hidden, heads, inner = (int(config[name]) for name in ("hidden_size", "num_attention_heads", "intermediate_size"))
        head = int(config.get("head_dim") or hidden // heads)
        held = 22 if config["model_type"].startswith("gemma") else 12
        return hidden, heads, heads * head, int(config.get("num_key_value_heads") or heads) * head, held * inner
    except (KeyError, TypeError, ValueError):
        return None


def trained_bytes(model):
    return sum(p.size * (2 * p.itemsize + 8) for _, p in tree_flatten(model.trainable_parameters()))


def computes_in_fp32(layer):
    return any(p.dtype == mx.float32 and p.ndim > 1 and "lora" not in name for name, p in tree_flatten(layer.parameters()))


class KeepLayers:
    """Layers to keep per batch shape under the peak `active + rest + kept * layer`: `layer` is what a kept layer holds
    until its backward, `rest` what a fully checkpointed step adds. Without sizes, `layer <= rest`."""

    def __init__(self, num_layers, setting="auto", budget=None, heads=None, sizes=None, trained=0):
        self.sizes, self.trained = sizes, trained
        self.num_layers, self.heads, self.fixed = num_layers, heads, None
        if setting != "auto":
            self.fixed = num_layers if setting == "max" else min(setting, num_layers)
        elif budget is None:
            self.fixed = 0
        self.budget = budget
        self.rest = self.layer = self.seen = self.active = None
        self.kept, self.changes, self.announced = {}, {}, False

    def _estimate(self, shape):
        hidden, heads, query, key_value, inner = self.sizes
        # Checked against what Llama, Qwen3 and Gemma 3 layers held on an M1.
        per_token = 4 * (4 * hidden + query + 2 * key_value) + 2 * (4 * hidden + 3 * query + 2 * key_value) + inner
        per_token += 4 * heads * shape[1]
        tokens = shape[0] * shape[1]
        self.layer = tokens * per_token
        self.rest = _HEAD_BYTES + self.trained + self.layer + 2 * tokens * hidden * self.num_layers
        self.seen = shape

    def _layer_at(self, value, seen, shape):
        ratio = shape[0] * shape[1] / (seen[0] * seen[1])
        scores = lambda rows, width: float("inf") if self.heads is None else 8 * self.heads * rows * width ** 2  # noqa: E731
        if shape[1] > seen[1]:
            return ratio * (value + min(value, scores(*seen[:2])) * (shape[1] / seen[1] - 1))
        if seen[1] >= _FUSED_WIDTH > shape[1]:
            return value * ratio + scores(*shape[:2])
        return value * ratio

    def _rest_at(self, value, seen, shape):
        media = float("inf") if shape[2] and not seen[2] else shape[2] / max(seen[2], 1)
        return max(value, self._layer_at(value, seen, shape), value * media)

    def choose(self, shape, remaining):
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
        if current is None or current * layer > room + 0.1 * self.budget or (
            fits - current >= max(1, self.num_layers // 8)
            and remaining >= _MIN_STEPS and self.changes[shape] < _MAX_CHANGES
        ):
            self.changes[shape] = self.changes.get(shape, -1) + 1
            self.kept[shape] = fits
        return self.kept[shape]

    def observe(self, shape, shared=1.0):
        if self.fixed is not None:
            return
        added = max(1, _get_peak_memory() - self.active)
        self.changes.setdefault(shape, 0)
        whole = added * shared  # the next batch of this shape may not share its prompt
        if self.rest is None:
            self.rest, self.layer, self.seen = whole, whole, shape
            return
        rest, kept = self._rest_at(self.rest, self.seen, shape), self.kept[shape]
        short = added / (rest + kept * self._layer_at(self.layer, self.seen, shape))
        if short > 1:
            self.rest, self.layer, rest = self.rest * short, self.layer * short, rest * short
        rest = min(whole, rest)
        layer = min(whole / max(kept, 1), self._layer_at(self.layer, self.seen, shape))
        if shape[0] * shape[1] >= self.seen[0] * self.seen[1] and shape[2] >= self.seen[2]:
            self.rest, self.layer, self.seen = rest, layer, shape
        else:
            self.layer = min(self.layer, self._layer_at(layer, shape, self.seen))
