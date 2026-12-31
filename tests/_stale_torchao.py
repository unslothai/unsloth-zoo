# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

HIDE_STALE_TORCHAO = """
import importlib.metadata as _md, sys as _sys
try:
    from packaging.version import Version as _V
    _ao, _peft = _V(_md.version("torchao")), _V(_md.version("peft"))
    # PEFT before 0.19 imports a class that torchao 0.18 dropped, for every LoRA layer.
    if _ao < _V("0.16") or _peft < _V("0.19") and _ao >= _V("0.18"):
        _sys.modules["torchao"] = None
except Exception:
    pass
"""


def with_prelude(code):
    return HIDE_STALE_TORCHAO + code
