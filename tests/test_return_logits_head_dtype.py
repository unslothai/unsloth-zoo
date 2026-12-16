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

"""Generated logits lines (UNSLOTH_RETURN_LOGITS=1, or no labels): a float16 decoder output into a float32 lm_head (Gemma 3 full finetuning on a
float16 GPU: float16 final RMSNorm, float32 trainable head) must give logits outside autocast, not a dtype error."""

import inspect
import os
import re
import types

import pytest
import torch

from unsloth_zoo import compiler


def _logits_lines(name, cls):
    source = inspect.getsource(cls.forward)
    new, fused = compiler.apply_fused_lm_head(source, name)
    assert fused, name
    lines = sorted({ln.strip() for ln in new.splitlines() if re.match(r"\s*logits = self\.lm_head\(", ln)})
    assert lines, new
    return lines


def _gemma3():
    try:
        from transformers.models.gemma3.modeling_gemma3 import Gemma3ForCausalLM
    except ImportError:
        pytest.skip(reason = "transformers without Gemma 3")
    return Gemma3ForCausalLM


@pytest.mark.parametrize("head_dtype", [torch.float32, torch.bfloat16])
def test_logits_lines_cast_decoder_output_to_the_head(monkeypatch, head_dtype):
    # Every head call the compiler emits for Gemma 3's forward (UNSLOTH_RETURN_LOGITS, no labels, softcap templates).
    lines = _logits_lines("Gemma3ForCausalLM", _gemma3())
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 16, bias = False).to(head_dtype)
    hidden = torch.randn(1, 3, 8).to(torch.float16)
    module = types.SimpleNamespace(lm_head = head)
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "1")
    want = torch.nn.functional.linear(hidden.to(head_dtype), head.weight)
    for line in lines:
        # The compiled module's namespace: its header imports lm_head_input.
        scope = dict(vars(compiler), self = module, hidden_states = hidden, slice_indices = slice(-3, None),
                     logits_to_keep = 0, os = os)
        exec(line, scope)
        logits = scope["logits"]
        assert logits.dtype == head_dtype, line
        torch.testing.assert_close(logits, want)


def test_lm_head_input_leaves_matching_and_non_float_heads_alone():
    from unsloth_zoo.fused_losses.forward_adapter import lm_head_input

    hidden = torch.randn(2, 4, dtype = torch.float16)
    same = torch.nn.Linear(4, 4, bias = False).half()
    assert lm_head_input(hidden, same) is hidden
    packed = types.SimpleNamespace(weight = torch.zeros(4, 2, dtype = torch.uint8))
    assert lm_head_input(hidden, packed) is hidden
    if hasattr(torch, "float8_e4m3fn"):
        fp8 = types.SimpleNamespace(weight = torch.zeros(4, 4).to(torch.float8_e4m3fn))
        assert lm_head_input(hidden, fp8) is hidden
    assert lm_head_input(hidden, types.SimpleNamespace()) is hidden


def test_lm_head_input_defers_to_autocast_and_compiles():
    from unsloth_zoo.fused_losses.forward_adapter import lm_head_input

    hidden = torch.randn(2, 4, dtype = torch.float16)
    head = torch.nn.Linear(4, 4, bias = False)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        assert lm_head_input(hidden, head) is hidden
    meta = torch.empty(2, 4, dtype = torch.float16, device = "meta")
    assert lm_head_input(meta, head).dtype == torch.float32

    compiled = torch.compile(lambda h: head(lm_head_input(h, head)), fullgraph = True, backend = "eager")
    torch.testing.assert_close(compiled(hidden), head(hidden.float()))


def test_lm_head_input_never_reads_a_packed_heads_weight():
    from unsloth_zoo.fused_losses.forward_adapter import lm_head_input

    class Packed(torch.nn.Module):
        _unsloth_packed_lm_head = True

        @property
        def weight(self):
            raise AssertionError("the packed head's whole weight was read")

        def unsloth_decode_rows(self, start, stop, dtype = None):
            raise AssertionError

    hidden = torch.randn(2, 4, dtype = torch.float16)
    assert lm_head_input(hidden, Packed()) is hidden


def test_lm_head_input_reads_the_resident_base_weight_of_a_wrapper():
    from unsloth_zoo.fused_losses.forward_adapter import lm_head_input

    class Wrapper(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.original_module = base

        @property
        def weight(self):
            raise AssertionError("the wrapper's merged weight was built")

    class Lora(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base_layer = base

    hidden = torch.randn(2, 4, dtype = torch.float16)
    head = Wrapper(Lora(torch.nn.Linear(4, 4, bias = False)))
    assert lm_head_input(hidden, head).dtype == torch.float32
    same = Wrapper(torch.nn.Linear(4, 4, bias = False).half())
    assert lm_head_input(hidden, same) is hidden


def test_lm_head_input_follows_the_active_saved_copy_of_a_modules_to_save_head():
    peft_other = pytest.importorskip("peft.utils.other")
    from unsloth_zoo.fused_losses.forward_adapter import lm_head_input

    head = peft_other.ModulesToSaveWrapper(torch.nn.Linear(4, 4, bias = False).half(), "default")
    head.modules_to_save["default"].float()  # upcast saved copy, frozen original stays float16
    hidden = torch.randn(2, 4)
    assert lm_head_input(hidden, head) is hidden
    assert head(lm_head_input(hidden, head)).dtype == torch.float32
    head._disable_adapters = True  # the original module runs
    assert lm_head_input(hidden, head).dtype == torch.float16
