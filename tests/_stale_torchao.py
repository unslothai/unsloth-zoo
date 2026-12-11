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

"""Prelude for test subprocesses that run PEFT without Unsloth. peft 0.19 - 0.21 raise on any LoRA when a torchao
older than 0.16 is installed (Colab ships 0.10); later peft releases warn and disable torchao support instead, and
Unsloth patches the raise in its own process. Nothing these subprocesses build is torchao-quantized, so such a stale
torchao is hidden; a current torchao, or none, is left alone."""

HIDE_STALE_TORCHAO = """
import importlib.metadata as _md, sys as _sys
try:
    from packaging.version import Version as _V
    if _V(_md.version("torchao")) < _V("0.16"):
        _sys.modules["torchao"] = None
except Exception:
    pass
"""


def with_prelude(code):
    """`code` (already dedented) with the stale-torchao prelude in front, for `python -c` or a written script."""
    return HIDE_STALE_TORCHAO + code
