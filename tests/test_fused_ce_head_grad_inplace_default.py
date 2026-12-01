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

"""The fused CE head gradient written into .grad in the forward is opt-in: off unless the env var is exactly 1."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLAG = "UNSLOTH_FUSED_CE_HEAD_GRAD_INPLACE"


def _flag(value):
    env = dict(os.environ, PYTHONPATH = ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.pop(FLAG, None)
    if value is not None:
        env[FLAG] = value
    proc = subprocess.run(
        [sys.executable, "-c", "from unsloth_zoo.fused_losses import fused_linear as fl; print('FLAG', fl._HEAD_INPLACE)"],
        capture_output = True, text = True, env = env, cwd = ROOT, timeout = 600,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("FLAG ")]
    assert proc.returncode == 0 and lines, proc.stdout[-2000:] + proc.stderr[-4000:]
    return lines[-1] == "FLAG True"


@pytest.mark.parametrize("value, expected", [(None, False), ("", False), ("0", False), ("1", True)])
def test_head_grad_inplace_is_opt_in(value, expected):
    assert _flag(value) is expected
