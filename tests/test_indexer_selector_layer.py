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

"""Transformers 5.28 moved the scoring of the sparse attention indexers into a layer of its own, `indexer.selector`,
which also holds `token_budget`, `softmax_scale` and `weights_proj`. The Unsloth forwards must still be installed there,
read those from the right layer and pick the same tokens as Transformers, for whole calls and for calls in chunks."""

import importlib
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import unsloth_zoo  # noqa: E402, F401
import unsloth_zoo.temporary_patches.glm5_next_sparse_flex as glm5  # noqa: E402
import unsloth_zoo.temporary_patches.qwen4_exp as qwen4  # noqa: E402
from unsloth_zoo.flex_attention import sparse_blocks  # noqa: E402
from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES  # noqa: E402

FAMILIES = {
    "qwen4_exp": ("Qwen4ExpTextQSAIndexer", "Qwen4ExpTextConfig"),
    "qwen4_moe": ("Qwen4MoeTextQSAIndexer", "Qwen4MoeTextConfig"),
    "glm5_next": ("Glm5NextTextIndexer", "Glm5NextTextConfig"),
    "deepseek_v32": ("DeepseekV32Indexer", "DeepseekV32Config"),
    "glm_moe_dsa": ("GlmMoeDsaIndexer", "GlmMoeDsaConfig"),
}
SMALL = dict(
    hidden_size=32, index_topk=8, index_n_heads=2, index_head_dim=8, q_lora_rank=16, qk_rope_head_dim=4, index_kpool=4,
    indexer_budget=8, indexer_compress_ratio=4, indexer_head_dim=8, indexer_kv_heads=1, indexer_n_heads=2,
)
ROWS, LENGTH = 2, 90


def _modeling(family):
    try:
        return importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    except ImportError:
        pytest.skip(f"this Transformers has no {family}")


def _transformers_forward(family, name):
    """The class's own forward from the file, also after it was patched in this process."""
    spec = importlib.util.find_spec(f"transformers.models.{family}.modeling_{family}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name).forward


def _small_indexer(family, modeling):
    name, config_name = FAMILIES[family]
    configuration = importlib.import_module(f"transformers.models.{family}.configuration_{family}")
    config = getattr(configuration, config_name)()
    for key, value in SMALL.items():
        if hasattr(config, key):
            setattr(config, key, value)
    config._attn_implementation = "eager"
    indexer = getattr(modeling, name)(config, 0)
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in indexer.parameters():
            parameter.normal_(0, 0.5)
    return indexer


def _inputs(family):
    torch.manual_seed(1)
    hidden, residual = torch.randn(ROWS, LENGTH, 32), torch.randn(ROWS, LENGTH, 16)
    dim = 8 if family.startswith("qwen4") else 4
    rope = (torch.randn(ROWS, LENGTH, dim).cos(), torch.randn(ROWS, LENGTH, dim).sin())
    counts = torch.arange(LENGTH + 1).repeat(ROWS, 1)
    counts[1] = (counts[1] - 7).clamp_min(0)  # left padding in the second row
    if family.startswith("qwen4"):
        return (hidden, rope), dict(attention_mask=counts)
    return ((hidden, residual) if family == "glm5_next" else (hidden, residual, rope)), dict(attention_mask=counts)


@pytest.mark.parametrize("chunked", [False, True], ids=["whole", "chunks"])
@pytest.mark.parametrize("family", FAMILIES)
def test_same_tokens_as_transformers(family, chunked, monkeypatch):
    modeling = _modeling(family)
    name = FAMILIES[family][0]
    if not hasattr(modeling, name):
        pytest.skip(f"this Transformers has no {name}")
    for patch in TEMPORARY_PATCHES:
        patch()
    if getattr(modeling, "select_indexer_tokens", None) is None and getattr(modeling, "select_compression_indices", None) is None:
        pytest.skip("this Transformers selects on masks, not on visible counts")
    forward = getattr(modeling, name).forward
    assert forward.__module__.startswith("unsloth_zoo"), "the Unsloth forward is not installed"
    if chunked:
        monkeypatch.setattr(sparse_blocks, "_q_ranges", lambda length, _: [(i, min(length, i + 16)) for i in range(0, length, 16)])
        monkeypatch.setattr(qwen4, "_qsa_topk_rows", lambda *_: 16)
        monkeypatch.setattr(glm5, "_unchunked_fits", lambda *_, **__: False)
    indexer = _small_indexer(family, modeling)
    args, kwargs = _inputs(family)
    with torch.no_grad():
        want = _transformers_forward(family, name)(indexer, *args, **kwargs)
        got = indexer(*args, **kwargs)
    assert torch.equal(want.long().sort(-1)[0], got.long().sort(-1)[0])


@pytest.mark.parametrize("family", ["qwen4_exp", "qwen4_moe"])
def test_budget_is_read_where_this_transformers_keeps_it(family):
    modeling = _modeling(family)
    indexer = _small_indexer(family, modeling)
    assert qwen4._qsa_selector(indexer).token_budget == SMALL["indexer_budget"]
    assert (qwen4._qsa_selector(indexer) is indexer) == (not hasattr(indexer, "selector"))
