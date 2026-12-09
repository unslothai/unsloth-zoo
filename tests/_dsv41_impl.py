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

"""DeepSeek-V4.1 test implementations, loaded without unsloth: no GPU init, no global patches."""

import importlib
import importlib.util
import os
import sys
import types

# Mirrors unsloth/models/deepseek_v41, so the package's own relative imports (`from ...rocm_build import`) resolve
# to unsloth's files without running unsloth/__init__.py.
NATIVE_ALIAS = "_unsloth_native_test.models.deepseek_v41"


def port():
    """transformers' (community port) deepseek_v41, or None."""
    try:
        if importlib.util.find_spec("transformers.models.deepseek_v41") is None:
            return None
        from transformers.models.deepseek_v41 import configuration_deepseek_v41 as configuration
        from transformers.models.deepseek_v41 import modeling_deepseek_v41 as modeling
    except Exception:
        return None
    return types.SimpleNamespace(
        name = "port", modeling = modeling, configuration = configuration,
        TextConfig = configuration.DeepseekV41TextConfig, register = lambda: None,
    )


def native():
    """Unsloth's native deepseek_v41, or None. Only used when transformers has no deepseek_v41 of its own."""
    if port() is not None:
        return None
    package = sys.modules.get("unsloth.models.deepseek_v41") or sys.modules.get(NATIVE_ALIAS)
    if package is None:
        try:
            spec = importlib.util.find_spec("unsloth")
        except Exception:
            spec = None
        locations = list(getattr(spec, "submodule_search_locations", None) or [])
        directory = os.path.join(locations[0], "models", "deepseek_v41") if locations else ""
        if not os.path.isfile(os.path.join(directory, "modeling.py")):
            return None
        root, models, _ = NATIVE_ALIAS.split(".")
        parents = ((root, locations[0]), (f"{root}.{models}", os.path.join(locations[0], "models")))
        for name, path in parents:
            if name not in sys.modules:
                parent = sys.modules[name] = types.ModuleType(name)
                parent.__path__ = [path]
        setattr(sys.modules[root], models, sys.modules[f"{root}.{models}"])
        spec = importlib.util.spec_from_file_location(
            NATIVE_ALIAS, os.path.join(directory, "__init__.py"), submodule_search_locations = [directory]
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules[NATIVE_ALIAS] = package
        try:
            spec.loader.exec_module(package)
        except Exception:
            sys.modules.pop(NATIVE_ALIAS, None)
            return None
        setattr(sys.modules[f"{root}.{models}"], NATIVE_ALIAS.split(".")[-1], package)
    modeling = importlib.import_module(package.__name__ + ".modeling")
    configuration = importlib.import_module(package.__name__ + ".configuration")
    return types.SimpleNamespace(
        name = "native", modeling = modeling, configuration = configuration,
        TextConfig = configuration.DeepseekV41TextConfig, register = package.register_deepseek_v41,
    )


def available():
    """[implementation, ...] to run the shared tests against."""
    return [impl for impl in (port(), native()) if impl is not None]


def pin_patch_target(impl, monkeypatch):
    """Point unsloth_zoo's deepseek_v41 patches at impl's modeling module for this test.

    The patches find the module by name (transformers' port, else unsloth.models.deepseek_v41.modeling, else any
    *deepseek_v41.modeling in sys.modules). native() loads its copy under NATIVE_ALIAS when unsloth's package is not
    imported yet, so once an earlier test in the same worker imports the real package the patches would resolve to that
    copy and leave impl's classes unwrapped. The resolver itself is covered by test_deepseek_v41_native_resolver.py."""
    import unsloth_zoo.temporary_patches.deepseek_v41 as patch_module

    monkeypatch.setattr(patch_module, "_modeling", lambda: impl.modeling)
