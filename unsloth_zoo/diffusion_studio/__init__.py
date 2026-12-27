# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import os

from .visual_engine import VisualServer, generate_visual, CANVAS


def canvas_player_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "canvas_player.html")


__all__ = ["VisualServer", "generate_visual", "CANVAS", "canvas_player_path"]
