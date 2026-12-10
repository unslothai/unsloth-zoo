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

"""bnb 4-bit gpt-oss training: the experts' float32 output goes back to a bf16 residual stream (fp16 keeps float32)."""

import inspect

import torch


def test_training_output_dtype(monkeypatch):
    from unsloth_zoo.temporary_patches import gpt_oss

    out = torch.randn(2, 3, 8, dtype = torch.float32)
    monkeypatch.delenv("UNSLOTH_GPT_OSS_BNB_FP32_RESIDUAL", raising = False)
    assert gpt_oss._bnb4bit_training_out(out, torch.zeros(1, dtype = torch.bfloat16)).dtype == torch.bfloat16
    # fp16 training keeps the float32 stream (overflow); a float32 stream stays float32
    assert gpt_oss._bnb4bit_training_out(out, torch.zeros(1, dtype = torch.float16)).dtype == torch.float32
    assert gpt_oss._bnb4bit_training_out(out, torch.zeros(1, dtype = torch.float32)).dtype == torch.float32
    monkeypatch.setenv("UNSLOTH_GPT_OSS_BNB_FP32_RESIDUAL", "1")
    assert gpt_oss._bnb4bit_training_out(out, torch.zeros(1, dtype = torch.bfloat16)).dtype == torch.float32


def test_every_training_return_goes_through_it():
    from unsloth_zoo.temporary_patches import gpt_oss

    native = inspect.getsource(gpt_oss.torch_native_forward)
    assert "return grouped\n" not in native
    assert "torch.float32 if self.training" not in native
    assert native.count("_bnb4bit_training_out(") == 2
    cls = next(c for c in vars(gpt_oss).values() if inspect.isclass(c) and hasattr(c, "_forward_grouped_bnb4bit"))
    assert "_bnb4bit_training_out(grouped, hidden_states)" in inspect.getsource(cls.forward)
