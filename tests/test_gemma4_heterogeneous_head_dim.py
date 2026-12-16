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

"""transformers >= 5.15 raises on Gemma-4 config.head_dim (256/512 per layer); never getattr it bare."""
import inspect

import pytest

import torch

import unsloth_zoo.cpu.trainer as cpu_trainer
import unsloth_zoo.empty_model as empty_model
import unsloth_zoo.vllm_utils as vllm_utils


def _gemma4_text_config():
    transformers = pytest.importorskip("transformers")
    config_class = getattr(transformers, "Gemma4TextConfig", None)
    if config_class is None:
        pytest.skip("transformers has no Gemma-4")
    return config_class(head_dim = 256, global_head_dim = 512)


def test_heterogeneous_head_dim_reads_do_not_raise():
    config = _gemma4_text_config()
    assert empty_model._global_config_value(config, "head_dim", None) == 256
    assert vllm_utils._config_get(config, "head_dim") == 512


def test_no_bare_global_head_dim_read_in_the_vllm_path():
    for module, name in ((empty_model, "create_empty_causal_lm"), (vllm_utils, "load_vllm")):
        source = inspect.getsource(getattr(module, name))
        assert 'getattr(causal_config, "head_dim"' not in source, name
        assert 'getattr(_text_config, "head_dim"' not in source, name


class _Layer:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _PerLayerConfig:
    """transformers >= 5.15 heterogeneous config on any version: per-layer attributes raise on a global read."""
    model_type = "fake"
    hidden_size = 64
    num_hidden_layers = 2
    vocab_size = 32

    def __init__(self, **per_layer):
        self._per_layer = per_layer
        self.per_layer_config = [_Layer(**{k: v[i] for k, v in per_layer.items()}) for i in range(2)]

    def __getattr__(self, name):
        if name in self.__dict__.get("_per_layer", {}):
            raise RuntimeError(f"'{name}' is a per-layer attribute")
        raise AttributeError(name)

    def get_text_config(self):
        return self


def test_config_get_reads_the_largest_layer():
    from unsloth_zoo.utils import _config_get

    config = _PerLayerConfig(head_dim = (256, 512), rope_parameters = ({"a": 1}, {"b": 2}))
    assert _config_get(config, "head_dim") == 512
    assert _config_get(config, "rope_parameters", "default") == "default"   # unorderable
    assert _config_get(config, "missing", 7) == 7


def test_flashinfer_check_sees_every_layer_head_size():
    assert vllm_utils._vllm_flashinfer_head_size_ok(_PerLayerConfig(head_dim = (128, 256))) is True
    assert vllm_utils._vllm_flashinfer_head_size_ok(_PerLayerConfig(head_dim = (96, 256))) is False


def test_cpu_estimate_uses_the_largest_layer():
    def estimate(config):
        model = torch.nn.Linear(2, 2)
        model.config = config
        return cpu_trainer._activation_bytes_without_checkpointing(model, 1, 8)

    per_layer = estimate(_PerLayerConfig(head_dim = (16, 32), intermediate_size = (128, 256),
                                         num_attention_heads = (2, 4), num_key_value_heads = (1, 2)))
    uniform = estimate(_PerLayerConfig(head_dim = (32, 32), intermediate_size = (256, 256),
                                       num_attention_heads = (4, 4), num_key_value_heads = (2, 2)))
    assert per_layer == uniform


def test_per_layer_head_dim_estimators_read_the_largest_layer():
    config = _gemma4_text_config()
    assert vllm_utils._vllm_flashinfer_head_size_ok(config) is False   # 512 is outside FlashInfer's sizes
    model = torch.nn.Linear(2, 2)
    model.config = config
    assert cpu_trainer._activation_bytes_without_checkpointing(model, 1, 8) > 0


def test_global_access_still_reads_the_largest_layer():
    from unsloth_zoo.utils import _config_get

    config = _gemma4_text_config()
    if not getattr(config, "per_layer_attributes", None):
        pytest.skip("transformers before 5.15 has no per-layer configs")
    config.allow_global_per_layer_attribute_access = True
    assert config.head_dim == 256
    assert _config_get(config, "head_dim") == 512


def test_cpu_estimate_counts_double_wide_mlps():
    def estimate(**kwargs):
        model = torch.nn.Linear(2, 2)
        model.config = _Layer(hidden_size = 64, num_hidden_layers = 4, intermediate_size = 128, vocab_size = 32,
                              num_attention_heads = 4, num_key_value_heads = 4, head_dim = 16, **kwargs)
        return cpu_trainer._activation_bytes_without_checkpointing(model, 1, 8)

    narrow = estimate()
    wide = estimate(use_double_wide_mlp = True, num_kv_shared_layers = 2)
    assert wide - narrow == 2 * 4 * 128 * 2 * 4 * 1 * 8   # 2 x 4 x intermediate x wide layers x element x tokens
    assert estimate(use_double_wide_mlp = False, num_kv_shared_layers = 2) == narrow


def test_cpu_estimate_pairs_kv_heads_with_their_layer_head_dim():
    model = torch.nn.Linear(2, 2)
    # Legacy Gemma-4 fields: sliding layers 4 kv heads x 16, the full-attention layer 1 kv head x 32 (k_eq_v).
    model.config = _Layer(hidden_size = 64, num_hidden_layers = 2, intermediate_size = 128, vocab_size = 32,
                          num_attention_heads = 4, num_key_value_heads = 4, head_dim = 16, global_head_dim = 32,
                          num_global_key_value_heads = 1, attention_k_eq_v = True,
                          layer_types = ["sliding_attention", "full_attention"])
    needed, loss, layers, kept, widest = cpu_trainer._activation_bytes_without_checkpointing(model, 1, 8, parts = True)
    per_layer = [9 * 64 + 3 * 4 * 16 + 4 * 128, 9 * 64 + 3 * 1 * 32 + 4 * 128]
    assert needed - loss == 2 * sum(per_layer) * 4 * 8
    assert widest == 2 * max(per_layer) * 4 * 8


def test_layer_values_win_over_an_unused_global_value():
    from unsloth_zoo.utils import _config_get

    class GlobalAccess:   # allow_global_per_layer_attribute_access: the global read succeeds
        head_dim = 512
        per_layer_attributes = {"head_dim"}
        per_layer_config = [_Layer(head_dim = 128), _Layer(head_dim = 256)]

    assert _config_get(GlobalAccess(), "head_dim") == 256
    assert vllm_utils._vllm_flashinfer_head_size_ok(GlobalAccess()) is True


def test_widest_layer_includes_eager_attention_scores():
    model = torch.nn.Linear(2, 2)
    model.config = _Layer(hidden_size = 64, num_hidden_layers = 4, intermediate_size = 128, vocab_size = 32,
                          num_attention_heads = 4, num_key_value_heads = 4, head_dim = 16,
                          _attn_implementation = "eager")
    needed, loss, layers, kept, widest = cpu_trainer._activation_bytes_without_checkpointing(model, 1, 8, parts = True)
    assert widest * layers == needed - loss   # uniform layers: the widest is the even share, scores included


def test_cpu_estimate_reads_gemma3n_per_layer_intermediate_sizes():
    # Gemma-3n's intermediate_size is a per-layer list (the long-sequence CPU estimate raised int() on it) and AltUp
    # carries altup_num_inputs hidden streams through each layer.
    transformers = pytest.importorskip("transformers")
    Gemma3nTextConfig = getattr(transformers, "Gemma3nTextConfig", None)
    if Gemma3nTextConfig is None:
        pytest.skip(reason = "Gemma3nTextConfig needs transformers >= 4.53")
    config = Gemma3nTextConfig(hidden_size = 64, num_hidden_layers = 4, intermediate_size = [128, 256, 128, 256],
                               num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, vocab_size = 32,
                               num_kv_shared_layers = 0, altup_num_inputs = 4)
    assert list(config.intermediate_size) == [128, 256, 128, 256]
    model = torch.nn.Linear(2, 2)
    model.config = config
    needed, loss, layers, kept, widest = cpu_trainer._activation_bytes_without_checkpointing(model, 1, 8, parts = True)
    per_layer = [9 * 64 * 4 + 3 * 2 * 16 + 4 * mlp for mlp in (128, 256, 128, 256)]
    assert layers == 4
    assert needed - loss == 2 * sum(per_layer) * 4 * 8
    assert widest == 2 * max(per_layer) * 4 * 8
    assert kept == 64 * 4 * 4 * 8
