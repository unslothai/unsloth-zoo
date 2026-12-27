# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = ["patch_datasets_missing_video_reader"]


def patch_datasets_missing_video_reader():
    """datasets < 4.8.4 imports the VideoReader that torchvision 0.26 removed."""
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
