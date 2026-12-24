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
"""Kept standalone so the CPU and MLX backends don't pull in dataset_utils."""

__all__ = ["patch_datasets_missing_video_reader"]


def patch_datasets_missing_video_reader():
    """Clear datasets' TORCHVISION_AVAILABLE (its only use is the VideoReader that torchvision 0.26 removed) for datasets < 4.8.4. True if cleared."""
    from importlib.metadata import PackageNotFoundError, version
    from packaging.version import Version
    try:
        if Version(version("datasets")) >= Version("4.8.4") or Version(version("torchvision")) < Version("0.26.0"):
            return False
        from datasets import config
    except (ImportError, PackageNotFoundError):
        return False
    config.TORCHVISION_AVAILABLE = False
    return True
