# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import inspect

import torch


def test_training_output_dtype(monkeypatch):
    from unsloth_zoo.temporary_patches import gpt_oss

    out = torch.randn(2, 3, 8, dtype = torch.float32)
    monkeypatch.delenv("UNSLOTH_GPT_OSS_BNB_FP32_RESIDUAL", raising = False)
    assert gpt_oss._bnb4bit_training_out(out, torch.zeros(1, dtype = torch.bfloat16)).dtype == torch.bfloat16
    assert gpt_oss._bnb4bit_training_out(out, torch.zeros(1, dtype = torch.float16)).dtype == torch.float32
    assert gpt_oss._bnb4bit_training_out(out, torch.zeros(1, dtype = torch.float32)).dtype == torch.float32
    monkeypatch.setenv("UNSLOTH_GPT_OSS_BNB_FP32_RESIDUAL", "1")
    assert gpt_oss._bnb4bit_training_out(out, torch.zeros(1, dtype = torch.bfloat16)).dtype == torch.float32


def test_every_training_return_goes_through_it():
    from unsloth_zoo.temporary_patches import gpt_oss

    native = inspect.getsource(gpt_oss.torch_native_forward)
    assert "return grouped\n" not in native
    assert "torch.float32 if self.training" not in native
    loop = inspect.getsource(gpt_oss._bnb4bit_expert_loop)
    assert native.count("_bnb4bit_training_out(") == 1 and loop.count("_bnb4bit_training_out(") == 1
    assert "return _bnb4bit_expert_loop(" in native and "torch.float32 if self.training" not in loop
    cls = next(c for c in vars(gpt_oss).values() if inspect.isclass(c) and hasattr(c, "_forward_grouped_bnb4bit"))
    assert "_bnb4bit_training_out(grouped, hidden_states)" in inspect.getsource(cls.forward)
