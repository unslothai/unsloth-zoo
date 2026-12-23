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

"""Names an install whose versions do not belong together. pip and uv step back to an old unsloth, without a word, when
a pinned torch is newer than the current release allows. Local metadata only, no network."""

import re
from importlib.metadata import PackageNotFoundError, requires, version

_OLD_MONTHS = 3


def _month(release):
    found = re.match(r"(\d{4})\.(\d+)", release)
    return int(found.group(1)) * 12 + int(found.group(2)) if found else None


def _old_unsloth_message(unsloth_version, zoo_version):
    old, new = _month(unsloth_version), _month(zoo_version)
    if old is None or new is None or new - old < _OLD_MONTHS: return None
    newest = ".".join(zoo_version.split(".")[:2])
    return (
        f"Unsloth: unsloth {unsloth_version} is {new - old} months older than unsloth_zoo {zoo_version}, so things may break. "
        "pip and uv pick an old unsloth when another package, often torch, is newer than the current one allows.\n"
        f'To fix: pip install --upgrade "unsloth>={newest}"'
    )


def _new_torch_message(torch_version, package, requirements):
    from packaging.requirements import Requirement
    from packaging.version import Version
    release = Version(Version(torch_version).base_version)
    for raw in requirements or ():
        if not re.match(r"torch\s*[(<>=!~]", raw) or "extra ==" in raw: continue
        specifier = Requirement(raw).specifier
        if any(s.operator == "<" and release >= Version(s.version) for s in specifier):
            return (
                f"Unsloth: torch {torch_version} is newer than {package} {version(package)} was tested with "
                f"(torch{specifier}), so things may break.\nTo fix: pip install --upgrade unsloth unsloth_zoo"
            )
    return None


def warn_about_versions(zoo_version):
    """Prints at most one message; never raises."""
    try:
        message = None
        try:
            message = _old_unsloth_message(version("unsloth"), zoo_version)
        except PackageNotFoundError:
            pass  # run from a source tree
        for package in ("unsloth_zoo", "unsloth"):
            if message is not None: break
            try:
                message = _new_torch_message(version("torch"), package, requires(package))
            except PackageNotFoundError:
                pass
        if message is not None: print(message)
    except Exception:
        pass
