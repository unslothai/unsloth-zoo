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

"""torch < 2.6 runs code from a crafted pickle even with weights_only=True. Never import torch at module level."""

__all__ = ["UnsafePickleError", "require_safe_torch_load"]


class UnsafePickleError(ValueError):
    pass


def require_safe_torch_load(path, instead, torch = None):
    """Call before torch.load of a file we did not write; `instead` names the safetensors way out."""
    from packaging.version import Version
    try:
        if torch is None:
            from importlib.metadata import version as installed_version
            version = installed_version("torch")
        else:
            version = str(torch.__version__)
    except Exception:
        return  # no torch, nothing to load with
    if Version(version).release < (2, 6):
        raise UnsafePickleError(
            f"Unsloth: {path} is a pickle, and torch {version} cannot load one safely. "
            f"Upgrade torch to 2.6 or newer, or {instead}."
        )
