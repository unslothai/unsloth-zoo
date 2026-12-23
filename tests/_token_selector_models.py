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

import torch
from torch import nn

_COMMON = dict(vocab_size = 256, hidden_size = 32, num_hidden_layers = 2, num_attention_heads = 4,
               bos_token_id = 0, eos_token_id = 1, pad_token_id = None, tie_word_embeddings = False)
_ROPE = {"rope_theta": 10000.0, "rope_type": "default"}


def _glm_moe_dsa():
    from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM
    return GlmMoeDsaForCausalLM, GlmMoeDsaConfig(
        **_COMMON, num_key_value_heads = 4, intermediate_size = 64, moe_intermediate_size = 32, first_k_dense_replace = 1,
        n_routed_experts = 4, n_shared_experts = 1, num_experts_per_tok = 2, q_lora_rank = 16, kv_lora_rank = 16,
        qk_rope_head_dim = 8, qk_nope_head_dim = 8, v_head_dim = 8, index_head_dim = 8, index_n_heads = 2, index_topk = 8,
        max_position_embeddings = 256, rope_parameters = _ROPE)


def _deepseek_v4():
    from transformers import DeepseekV4Config, DeepseekV4ForCausalLM
    return DeepseekV4ForCausalLM, DeepseekV4Config(
        **_COMMON, num_key_value_heads = 1, head_dim = 16, moe_intermediate_size = 32, n_routed_experts = 4,
        n_shared_experts = 1, num_experts_per_tok = 2, q_lora_rank = 16, o_lora_rank = 16, o_groups = 2,
        index_head_dim = 8, index_n_heads = 2, index_topk = 4, num_nextn_predict_layers = 0, max_position_embeddings = 256,
        qk_rope_head_dim = 8, layer_types = ["compressed_sparse_attention"] * 2, mlp_layer_types = ["moe"] * 2)


def _minimax_m3_vl():
    import inspect
    from transformers import MiniMaxM3SparseForConditionalGeneration, MiniMaxM3VLConfig
    from transformers.models.minimax_m3_vl import modeling_minimax_m3_vl
    # Older transformers spell the sparse layer type differently, and build a layer of an unknown type without its indexer.
    source = inspect.getsource(modeling_minimax_m3_vl)
    sparse = "indexed_attention" if '"indexed_attention"' in source else "minimax_m3_sparse"
    text = dict(_COMMON, num_key_value_heads = 2, head_dim = 8, intermediate_size = 32, dense_intermediate_size = 32,
                shared_intermediate_size = 32, num_local_experts = 4, num_experts_per_tok = 2, rotary_dim = 8,
                index_head_dim = 8, index_n_heads = 2, index_block_size = 4, index_topk_blocks = 2,
                layer_types = [sparse] * 2, mlp_layer_types = ["dense"] * 2, max_position_embeddings = 256,
                rope_parameters = _ROPE)
    vision = dict(hidden_size = 32, intermediate_size = 32, num_attention_heads = 4, num_hidden_layers = 1, image_size = 56)
    return MiniMaxM3SparseForConditionalGeneration, MiniMaxM3VLConfig(
        text_config = text, vision_config = vision, image_token_index = 250, video_token_index = 251,
        projector_hidden_size = 32, merged_hidden_size = 128, tie_word_embeddings = False)


REAL = {"glm_moe_dsa": _glm_moe_dsa, "deepseek_v4": _deepseek_v4, "minimax_m3_vl": _minimax_m3_vl}


def real_model(name):
    try:
        cls, config = REAL[name]()
    except ImportError:
        return None
    torch.manual_seed(0)
    return cls._from_config(config, dtype = torch.float32)


class _Indexer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16, bias = False)
        self.k_proj = nn.Linear(16, 16, bias = False)
        self.weights_proj = nn.Linear(16, 1, bias = False)

    def forward(self, x):
        scores = self.q_proj(x) @ self.k_proj(x).transpose(-1, -2) * self.weights_proj(x)
        return scores.topk(2, dim = -1).indices


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, name, nn.Linear(16, 16, bias = False))
        self.indexer = _Indexer()

    def forward(self, x):
        scores = self.q_proj(x) @ self.k_proj(x).transpose(-1, -2)
        picked = torch.zeros_like(scores).scatter(-1, self.indexer(x), 1.0)
        return self.o_proj(torch.softmax(scores + picked.clamp(min = 1e-6).log(), -1) @ self.v_proj(x))


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attention()
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(16, 16, bias = False)

    def forward(self, x):
        x = x + self.self_attn(x)
        return x + self.mlp.gate_proj(x)


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(64, 16)
        self.layers = nn.ModuleList([_Layer(), _Layer()])


def own_model():
    """Same shape on transformers' base classes, not a model class, so any transformers version runs it."""
    from transformers import GenerationMixin, LlamaConfig, PreTrainedModel

    class SparseForCausalLM(PreTrainedModel, GenerationMixin):
        config_class = LlamaConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = _Decoder()
            self.lm_head = nn.Linear(16, 64, bias = False)

        def _init_weights(self, module):
            pass

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids = None, labels = None, **kwargs):
            x = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                x = layer(x)
            logits = self.lm_head(x)
            loss = None if labels is None else nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
            return {"loss": loss, "logits": logits}

    torch.manual_seed(0)
    return SparseForCausalLM(LlamaConfig(vocab_size = 64, hidden_size = 16, num_hidden_layers = 2, num_attention_heads = 1))


def build(name):
    return own_model() if name == "own" else real_model(name)


def plain_lora(model, targets):
    """Plain PEFT LoRA with its torchao probe off: PEFT 0.18 cannot import a newer torchao."""
    import peft.tuners.lora.torchao as peft_torchao
    from peft import LoraConfig, get_peft_model
    peft_torchao.is_torchao_available = lambda: False
    return get_peft_model(model, LoraConfig(r = 4, target_modules = targets))
