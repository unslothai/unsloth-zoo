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

"""Apart from saving_utils, whose import loads the GPU patches: CPU and MLX loaders use this too."""

import ntpath
import posixpath


def _shard_name_stays_inside(name):
    """Checks both POSIX and Windows rules, as exports move between them."""
    if not isinstance(name, str) or not name:
        return False
    if "\x00" in name:
        # `os.path.exists` raises on NUL.
        return False
    if ntpath.splitdrive(name)[0]:
        # Reject any drive: `C:..\\x` is not absolute.
        return False
    # Windows trims trailing spaces and periods, so `.. .` opens as `..`; a plain rstrip would miss that.
    def _as_windows_opens_it(component):
        if component and not (set(component) - {".", " "}):
            _dots = component.count(".")
            return "" if _dots == 0 else ("." if _dots == 1 else "..")
        return component.rstrip(" .")

    _windows_view = "\\".join(
        _as_windows_opens_it(_component)
        for _component in name.replace("/", "\\").split("\\")
    )
    for _candidate in (name, _windows_view):
        for _module in (posixpath, ntpath):
            if _module.isabs(_candidate):
                return False
            if _candidate[:1] in ("\\", "/"):
                # Rooted but drive-relative: `ntpath.isabs` may be False, yet it lands at the current drive's root.
                return False
            # Normalise the candidate alone: a sibling of a stand-in root's name can fool a prefix test.
            _normalized = _module.normpath(_candidate)
            if _normalized in (_module.curdir, _module.pardir):
                return False
            if _normalized.startswith(_module.pardir + _module.sep):
                return False
    return True
