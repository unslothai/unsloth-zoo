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


"""CPU loader: a rope_scaling / rope_parameters override keeps the checkpoint's rope_theta, as on GPU."""

import pytest
import torch

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
BASE = 12345.0


@pytest.mark.parametrize(
    "key, override",
    [
        ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
        ("rope_scaling", {"type": "linear", "factor": 2.0}),
        ("rope_parameters", {"rope_type": "linear", "factor": 2.0}),
    ],
)
def test_rope_override_keeps_the_checkpoint_base(tmp_path, key, override):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from unsloth_zoo.cpu.loader import FastCPUModel

    source = AutoModelForCausalLM.from_pretrained(TINY)
    if getattr(source.config, "rope_parameters", None) is None:
        pytest.skip("rope_theta is its own config field before transformers 5")
    source.config.rope_parameters["rope_theta"] = BASE
    source.save_pretrained(tmp_path)
    AutoTokenizer.from_pretrained(TINY).save_pretrained(tmp_path)

    model, _ = FastCPUModel.from_pretrained(
        str(tmp_path), load_in_4bit = False, dtype = torch.float32, **{key: override}
    )
    assert model.config.rope_parameters["rope_theta"] == BASE
    assert model.config.rope_parameters["rope_type"] == "linear"
    assert model.config.rope_parameters["factor"] == 2.0
