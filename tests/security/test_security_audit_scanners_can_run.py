# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Both scanners are continue-on-error, so one that cannot run still shows green."""

import re
from pathlib import Path

import yaml

TEXT = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "security-audit.yml").read_text(encoding = "utf-8")
STEPS = yaml.safe_load(TEXT)["jobs"]["advisory-audit"]["steps"]


def _step(key, value):
    return next(step for step in STEPS if value in step.get(key, ""))


def test_scanner_image_host_is_reachable():
    allowed = _step("uses", "step-security/harden-runner")["with"]["allowed-endpoints"].split()
    assert {"ghcr.io:443", "pkg-containers.githubusercontent.com:443"} <= set(allowed)


def test_secret_scan_has_commits_to_scan():
    # A branch name as base is the same commit as HEAD on main, which stops the action.
    options = _step("uses", "trufflesecurity/trufflehog")["with"]
    assert "default_branch" not in options["base"] and options["base"] != options["head"]


def test_secret_scan_image_matches_the_action_release():
    release = re.search(r"trufflesecurity/trufflehog@[0-9a-f]{40}\s+# v(\S+)", TEXT).group(1)
    version = _step("uses", "trufflesecurity/trufflehog")["with"].get("version", "latest")
    assert re.fullmatch(re.escape(release) + r"@sha256:[0-9a-f]{64}", version), (
        f"set `version:` to {release}@<digest of ghcr.io/trufflesecurity/trufflehog:{release}>, not {version}"
    )


def test_secret_scan_reports_secrets_it_could_not_check():
    assert "--results=verified,unknown" in _step("uses", "trufflesecurity/trufflehog")["with"]["extra_args"].split()


def test_dependency_audit_gets_pinned_versions_and_shows_its_errors():
    # pip-audit exits with a usage error on version ranges with --disable-pip.
    run = _step("name", "pip-audit (")["run"]
    assert "|| true" not in run
    assert "uv pip compile" in run and "--no-deps --disable-pip" in run


def test_secret_scan_logs_how_many_commits_it_scanned():
    assert "--log-level=2" in _step("uses", "trufflesecurity/trufflehog")["with"]["extra_args"].split()
