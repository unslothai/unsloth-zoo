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

"""Unsloth's in-backward optimizer keeps the gradient of every weight that two forwards of a step use. A forward whose
graph is dropped gives no gradient, so it must not count."""

import sys

__all__ = ["WeightUses"]


class WeightUses:
    """The uses counted so far; `restore()` forgets the forwards since then. Does nothing without that optimizer."""
    def __init__(self, module):
        active = getattr(sys.modules.get("unsloth.optimizers.auto_fit"), "_ACTIVE", None)
        optimizers = {}
        if active:
            for p in module.parameters():
                optimizer = active.get(id(p))
                if getattr(optimizer, "_armed", False) and hasattr(optimizer, "_calls"):
                    optimizers[id(optimizer)] = optimizer
        self.counted = [(optimizer, dict(optimizer._calls)) for optimizer in optimizers.values()]

    def restore(self):
        for optimizer, calls in self.counted:
            optimizer._calls = dict(calls)
pass
