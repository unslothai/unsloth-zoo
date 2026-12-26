# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
    return HIDE_STALE_TORCHAO + code
