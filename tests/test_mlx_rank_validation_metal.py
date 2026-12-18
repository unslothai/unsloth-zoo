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


"""MLX get_peft_model: r must be a positive integer, as on the CPU path (PEFT's LoraConfig)."""

import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from mlx_simulation import mlx_is_simulated  # noqa: E402

pytestmark = pytest.mark.skipif(
    mlx_is_simulated() or not mx.metal.is_available(), reason = "requires real MLX on Apple Silicon Metal"
)


@pytest.fixture(scope = "module")
def base_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-llama-base")
    config = transformers.LlamaConfig(
        vocab_size = 32000, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 128,
    )
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(config).to(torch.float32).save_pretrained(path, safe_serialization = True)
    transformers.AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer").save_pretrained(path)
    return str(path)


def _load(base_dir):
    from unsloth_zoo.mlx.loader import FastMLXModel
    model, _ = FastMLXModel.from_pretrained(base_dir, max_seq_length = 64, load_in_4bit = False, dtype = "float32")
    return FastMLXModel, model


@pytest.mark.parametrize("r", [0, -8, 2.5, "8", True])
@pytest.mark.parametrize("use_rslora", [False, True])
def test_bad_rank_raises_value_error(base_dir, r, use_rslora):
    loader, model = _load(base_dir)
    with pytest.raises(ValueError, match = "r must be a positive integer"):
        loader.get_peft_model(model, r = r, use_rslora = use_rslora)


def test_positive_rank_still_works(base_dir):
    loader, model = _load(base_dir)
    loader.get_peft_model(model, r = 4)


def test_numpy_integer_rank_still_works(base_dir):
    import numpy as np
    loader, model = _load(base_dir)
    loader.get_peft_model(model, r = np.int64(4))
