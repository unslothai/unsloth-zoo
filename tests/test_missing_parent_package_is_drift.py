# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import importlib
import pathlib
import sys

import pytest

# tests/ is not a package; unsloth's tests/__init__.py made CI resolve a sibling's package.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from test_temporary_patches_exhaustive import (  # noqa: E402
    _names_the_target as _names_the_target_patches,
)
from test_upstream_signatures import (  # noqa: E402
    _names_the_target as _names_the_target_signatures,
)

PREDICATES = pytest.mark.parametrize(
    "predicate",
    [_names_the_target_patches, _names_the_target_signatures],
    ids = ["temporary_patches_exhaustive", "upstream_signatures"],
)


def _module_not_found(name):
    return ModuleNotFoundError(f"No module named {name!r}", name = name)


def test_a_missing_parent_package_really_is_reported_as_the_parent():
    with pytest.raises(ModuleNotFoundError) as excinfo:
        importlib.import_module("transformers.models.unsloth_no_such_pkg.modeling_x")
    assert excinfo.value.name == "transformers.models.unsloth_no_such_pkg"


@PREDICATES
def test_removed_parent_package_counts_as_the_target(predicate):
    exc = _module_not_found("transformers.models.siglip")
    assert predicate(exc, "transformers.models.siglip.modeling_siglip"), (
        "a removed parent package must be reported as the target going away, "
        "not as a broken dependency"
    )


@PREDICATES
@pytest.mark.parametrize(
    "missing",
    ["transformers.models.siglip.modeling_siglip", "transformers.models", "transformers"],
)
def test_every_package_prefix_counts_as_the_target(predicate, missing):
    assert predicate(_module_not_found(missing), "transformers.models.siglip.modeling_siglip")


@PREDICATES
@pytest.mark.parametrize("missing", ["timm", "timm.data", "torchvision"])
def test_a_broken_dependency_still_does_not_count(predicate, missing):
    assert not predicate(_module_not_found(missing), "transformers.models.gemma3n.configuration_gemma3n")


@PREDICATES
def test_a_prefix_that_is_not_a_package_boundary_does_not_count(predicate):
    assert not predicate(
        _module_not_found("transformers.models.siglip"),
        "transformers.models.siglipx.modeling_x",
    )


@PREDICATES
def test_an_unnamed_module_not_found_does_not_count(predicate):
    assert not predicate(_module_not_found(None), "transformers.models.siglip.modeling_siglip")
