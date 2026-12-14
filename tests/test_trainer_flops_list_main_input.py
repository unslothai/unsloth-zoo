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

"""Trainer.floating_point_ops with a list-valued main input (Nemotron-3-Nano-Omni pixel_values). CPU only."""

from collections import UserDict

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer


@pytest.fixture(scope = "module")
def trainer():
    try:
        from unsloth_zoo.temporary_patches.misc import patch_trainer_flops_list_main_input
    except ImportError:
        patch_trainer_flops_list_main_input = lambda: None
    patch_trainer_flops_list_main_input()

    class TinyPixelMain(LlamaForCausalLM):
        main_input_name = "pixel_values"

    config = LlamaConfig(
        vocab_size = 32, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 1, max_position_embeddings = 64,
    )
    trainer = Trainer.__new__(Trainer)
    trainer.model = TinyPixelMain(config)
    return trainer


def test_list_main_input_counted(trainer):
    n_params = trainer.model.num_parameters(exclude_embeddings = True)
    tiles = [torch.zeros(3, 8, 8), torch.zeros(3, 8, 12)]
    assert trainer.floating_point_ops({"pixel_values": tiles}) == 6 * (192 + 288) * n_params
    assert trainer.floating_point_ops({"pixel_values": tuple(tiles)}) == 6 * (192 + 288) * n_params


def test_batch_feature_list_main_input_counted(trainer):
    n_params = trainer.model.num_parameters(exclude_embeddings = True)
    tiles = [torch.zeros(3, 8, 8), torch.zeros(3, 8, 12)]
    assert trainer.floating_point_ops(UserDict({"pixel_values": tiles})) == 6 * (192 + 288) * n_params


def test_tensor_main_input_unchanged(trainer):
    n_params = trainer.model.num_parameters(exclude_embeddings = True)
    pixel_values = torch.zeros(2, 3, 8, 8)
    assert trainer.floating_point_ops({"pixel_values": pixel_values}) == 6 * 384 * n_params


def test_list_of_non_tensors_counts_zero(trainer):
    assert trainer.floating_point_ops({"pixel_values": ["a.png", "b.png"]}) == 0


def _text_trainer():
    config = LlamaConfig(
        vocab_size = 32, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 1, max_position_embeddings = 64,
    )
    trainer = Trainer.__new__(Trainer)
    trainer.model = LlamaForCausalLM(config)
    trainer.state = object()
    return trainer


def test_flops_walk_the_model_once_per_train_call(trainer, monkeypatch):
    # floating_point_ops runs every step; num_parameters walks every module and parameter.
    text = _text_trainer()
    n_params = text.model.num_parameters(exclude_embeddings = True)
    calls = []
    original = type(text.model).num_parameters
    monkeypatch.setattr(
        type(text.model), "num_parameters",
        lambda self, *a, **k: calls.append(1) or original(self, *a, **k),
    )
    for tokens in (8, 24, 5, 24):
        ids = torch.zeros(1, tokens, dtype = torch.long)
        assert text.floating_point_ops({"input_ids": ids}) == 6 * tokens * n_params
    assert len(calls) == 1
    # trainer.state is rebuilt by every train() call, which measures again.
    text.state = object()
    assert text.floating_point_ops({"input_ids": torch.zeros(1, 3, dtype = torch.long)}) == 6 * 3 * n_params
    assert len(calls) == 2


def test_a_model_with_its_own_flop_count_is_never_cached(trainer):
    # transformers 4.x delegates to model.floating_point_ops, which may be nonlinear in the token count.
    class QuadraticFlops(LlamaForCausalLM):
        def floating_point_ops(self, input_dict, exclude_embeddings = True):
            return 6 * input_dict["input_ids"].numel() ** 2

    text = _text_trainer()
    text.model = QuadraticFlops(text.model.config)
    unpatched = Trainer.floating_point_ops.__wrapped__
    for tokens in (8, 24, 5):
        inputs = {"input_ids": torch.zeros(1, tokens, dtype = torch.long)}
        assert text.floating_point_ops(inputs) == unpatched(text, inputs)


def test_delegation_is_read_from_the_class_not_trainer_source(monkeypatch):
    # A reworded or unreadable Trainer.floating_point_ops must not change the decision: on transformers 4.x a model's
    # own flop count is still used, on 5.x the stock count still works.
    import inspect
    from unsloth_zoo.temporary_patches import misc
    from transformers.modeling_utils import ModuleUtilsMixin

    class QuadraticFlops(LlamaForCausalLM):
        def floating_point_ops(self, input_dict, exclude_embeddings = True):
            return 6 * input_dict["input_ids"].numel() ** 2

    stock = Trainer.__dict__["floating_point_ops"]
    while getattr(stock, "_unsloth_list_main_input", False):
        stock = stock.__wrapped__
    for source in ("        return getattr(self.model, 'floating_point_ops')(inputs)\n", None):
        def getsource(obj, _source = source):
            if _source is None:
                raise OSError("could not get source code")
            return _source

        monkeypatch.setattr(inspect, "getsource", getsource)
        monkeypatch.setattr(Trainer, "floating_point_ops", stock)
        misc.patch_trainer_flops_list_main_input()
        text = _text_trainer()
        inputs = {"input_ids": torch.zeros(1, 7, dtype = torch.long)}
        if hasattr(ModuleUtilsMixin, "floating_point_ops"):
            text.model = QuadraticFlops(text.model.config)
            assert text.floating_point_ops(inputs) == 6 * 49
        else:
            assert text.floating_point_ops(inputs) == 6 * 7 * text.model.num_parameters(exclude_embeddings = True)
