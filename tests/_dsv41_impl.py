# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib
import importlib.util
import os
import sys
import types

# Mirrors unsloth/models/deepseek_v41 so relative imports skip unsloth/__init__.py.
NATIVE_ALIAS = "_unsloth_native_test.models.deepseek_v41"


def port():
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
    return [impl for impl in (port(), native()) if impl is not None]


def pin_patch_target(impl, monkeypatch):
    """native() may load a second copy, so patch impl's module."""
    import unsloth_zoo.temporary_patches.deepseek_v41 as patch_module

    monkeypatch.setattr(patch_module, "_modeling", lambda: impl.modeling)
