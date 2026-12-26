# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Globals are copied for loaders by file path."""

import sys

from unsloth_zoo_downloads import hf_cache_state as _module

globals().update({name: value for name, value in vars(_module).items() if not name.startswith("__")})
if __name__ == "unsloth_zoo.hf_cache_state":
    sys.modules[__name__] = _module
