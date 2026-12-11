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

"""CPU: which bitsandbytes releases the Optimizer8bit.step sync patch engages on (versions mocked)."""

import inspect

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")

from unsloth_zoo.temporary_patches import bitsandbytes_optimizer_sync as S


def _original_step():
    import bitsandbytes.optim.optimizer as m
    step = m.Optimizer8bit.__dict__["step"]
    return getattr(step, "_unsloth_original_step", step)


def _known_shape():
    return S._step_shape(inspect.getsource(_original_step())) in (
        S._step_shape(S._STEP_TORCH_SYNC), S._step_shape(S._STEP_SYNC_GPU)
    )


def test_installed_step_shape_is_known_in_window():
    if not S._bnb_version_in_window():
        pytest.skip(reason = f"bitsandbytes {bnb.__version__} is outside the patch window, so the step stays unpatched")
    assert _known_shape(), bnb.__version__


@pytest.mark.parametrize("version, engaged", [
    ("0.50.2", True),
    ("0.51.0", True),   # Optimizer8bit.step unchanged from 0.50.x
    ("0.51.3", True),
    ("0.52.0", False),  # off until its step is checked
    ("0.44.1", False),
])
def test_version_window(version, engaged, monkeypatch):
    if not hasattr(torch._C, "_cuda_getCurrentRawStream"):
        pytest.skip(reason = "this torch build has no _cuda_getCurrentRawStream, so the patch never engages")
    if not _known_shape():
        pytest.skip(reason = f"installed bitsandbytes {bnb.__version__} has another step shape, so the window cannot be exercised")
    import importlib.metadata
    import bitsandbytes.optim.optimizer as m
    monkeypatch.setattr(m.Optimizer8bit, "step", _original_step())  # restored after the test
    real_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version",
        lambda name: version if name == "bitsandbytes" else real_version(name),
    )
    S.patch_bitsandbytes_optimizer_step_sync()
    assert bool(getattr(m.Optimizer8bit.__dict__["step"], S._PATCHED_FLAG, False)) is engaged
