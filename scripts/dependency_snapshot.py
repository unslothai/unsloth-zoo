#!/usr/bin/env python3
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

"""Submits what Dependabot cannot see: the `pip` branch, and the packages our code installs.

Dependabot alerts read only the default branch's manifests, and PyPI releases are made from
`pip`. This resolves that branch's pyproject.toml and the installs below as a user's installer
would, without installing or running anything, and sends one dependency snapshot.

    python3 scripts/dependency_snapshot.py build --pip-tree DIR --output snapshot.json
    python3 scripts/dependency_snapshot.py submit snapshot.json        # needs GITHUB_TOKEN
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "unslothai/unsloth-zoo"
MANIFEST = "pip branch (PyPI releases)"
# A snapshot replaces the last one, so a hole in it would close alerts. Today's has over 100.
MINIMUM_PACKAGES = 60

# file -> (install commands in it, what they install, with --no-deps). tests/security/test_dependency_snapshot.py
# fails when a file gains one. A version is read from the file itself, next to the name.
CODE_INSTALLS = {
    "unsloth_zoo/llama_cpp.py": (4, ("gguf", "protobuf", "sentencepiece", "mistral-common"), False),
    "unsloth_zoo/mlx/utils.py": (2, ("gguf", "protobuf", "sentencepiece"), False),
    "unsloth_zoo/vllm_bnb.py": (2, ("vllm-bnb-plugin",), True),
}

PLATFORMS = ("x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "aarch64-apple-darwin")
# The newest Python most users have. Older ones get older releases nobody can move for them.
PYTHON = "3.13"


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def base_name(spec: str) -> str:
    return canonical(re.split(r"[\s\[=<>!~;@]", spec.strip(), maxsplit = 1)[0])


def requirement_groups(text: str) -> dict:
    """The core dependencies and each extra, as a user installs them."""
    import tomllib
    project = tomllib.loads(text)["project"]
    own = canonical(project["name"])
    core = project["dependencies"]
    groups = {"core dependencies": core}
    for name, items in project.get("optional-dependencies", {}).items():
        groups[name] = core + [i for i in items if base_name(i) != own and "@" not in i]
    return groups


def parse_pins(text: str) -> set:
    found = re.findall(r"^([A-Za-z0-9][\w.-]*)(?:\[[^\]]*\])?==([^\s;\\]+)", text, re.M)
    return {(canonical(name), version) for name, version in found}


def resolve(specs: list, platform: str, no_deps: bool = False) -> set:
    """Every (name, version) an installer picks; --no-build keeps package code from running."""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "requirements.in"
        source.write_text("\n".join(specs) + "\n")
        command = ["uv", "pip", "compile", str(source), "--quiet", "--no-config", "--no-build"]
        command += ["--python-platform", platform, "--python-version", PYTHON]
        command += ["--no-header", "--no-annotate", *(["--no-deps"] if no_deps else [])]
        env = {
            **os.environ,
            "MACOSX_DEPLOYMENT_TARGET": "15.0",
            # Any Python can resolve for another one; the workflow's egress block refuses the download.
            "UV_PYTHON_DOWNLOADS": "never",
        }
        for attempt in range(3):
            done = subprocess.run(command, capture_output = True, text = True, env = env, cwd = tmp)
            if done.returncode == 0:
                return parse_pins(done.stdout)
            if "No solution found" in done.stderr:
                break
    raise SystemExit(f"::error::{platform}: {' '.join(done.stderr.split())[:600]}")


def code_specs(tree: Path, file: str) -> list:
    """What one file installs, with the version pinned in it."""
    path = tree / file
    if not path.exists():
        return []
    text = path.read_text(encoding = "utf-8")
    out = []
    for name in CODE_INSTALLS[file][1]:
        pin = re.search(rf"\b{name.replace('-', '[-_]')}==[\w.]+", text)
        out.append(pin.group(0) if pin else name)
    return out


def manifest(name: str, source: str, branch: str, found: set, direct: set) -> dict:
    resolved = {
        f"{package}@{version}": {
            "package_url": f"pkg:pypi/{package}@{version}",
            "relationship": "direct" if package in direct else "indirect",
            "scope": "runtime",
        }
        for package, version in sorted(found)
    }
    return {
        "name": name,
        "file": {"source_location": source},
        "metadata": {"branch": branch},
        "resolved": resolved,
    }


def build(tree: Path, pip_tree: Path, sha: str, ref: str, repository: str) -> dict:
    groups = requirement_groups((pip_tree / "pyproject.toml").read_text(encoding = "utf-8"))
    found: set = set()
    direct = {base_name(s) for specs in groups.values() for s in specs}
    for name, specs in groups.items():
        for platform in PLATFORMS:
            # The mlx extra only installs on a Mac.
            if "mlx" in name and "darwin" not in platform:
                continue
            found |= resolve(specs, platform)
    manifests = {}
    for file, (_, _, no_deps) in CODE_INSTALLS.items():
        # Alone, not with the core list: pip upgrades these in whatever environment it finds.
        for branch, root in (("main", tree), ("pip", pip_tree)):
            specs = code_specs(root, file)
            rows = set().union(*(resolve([s], PLATFORMS[0], no_deps) for s in specs))
            if branch == "pip":
                found |= rows
                direct |= {base_name(s) for s in specs}
            elif rows:
                title = f"{file} (packages this file installs)"
                manifests[title] = manifest(title, file, branch, rows, {base_name(s) for s in specs})
    manifests[MANIFEST] = manifest(MANIFEST, "pyproject.toml", "pip", found, direct)
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    run = os.environ.get("GITHUB_RUN_ID", "local")
    return {
        "version": 0,
        "sha": sha,
        "ref": ref,
        # The newest snapshot of one correlator and detector replaces the older one: keep both fixed.
        "job": {
            "correlator": "dependency-snapshot",
            "id": run,
            "html_url": f"{server}/{repository}/actions/runs/{run}",
        },
        "detector": {
            "name": "unsloth-dependency-snapshot",
            "version": "1",
            "url": f"{server}/{repository}/blob/main/scripts/dependency_snapshot.py",
        },
        "scanned": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifests": manifests,
    }


def refusal(data: dict) -> str | None:
    """Why a snapshot must not be sent, or None."""
    if not re.fullmatch(r"[0-9a-f]{40}", data.get("sha", "")):
        return "no commit to attach the snapshot to"
    if not data.get("ref", "").startswith("refs/heads/"):
        return "no branch to attach the snapshot to"
    manifests = data.get("manifests", {})
    if len(manifests) <= len(CODE_INSTALLS):
        return f"{len(manifests)} manifests, expected {len(CODE_INSTALLS) + 1}"
    count = len(manifests.get(MANIFEST, {}).get("resolved", {}))
    if count < MINIMUM_PACKAGES:
        return f"{count} packages, expected at least {MINIMUM_PACKAGES}"
    return None


def submit(data: dict, repository: str, token: str) -> str:
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    request = urllib.request.Request(
        f"{api}/repos/{repository}/dependency-graph/snapshots",
        data = json.dumps(data).encode(),
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method = "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout = 120) as response:
            return json.load(response).get("message", "")
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"GitHub refused the snapshot: {exc.code} {exc.read().decode()[:500]}") from exc


def _head() -> str:
    command = ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]
    return subprocess.run(command, capture_output = True, text = True).stdout.strip()


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    commands = parser.add_subparsers(dest = "command", required = True)
    repository = os.environ.get("GITHUB_REPOSITORY", REPOSITORY)
    make = commands.add_parser("build", help = "resolve and write the snapshot")
    make.add_argument("--pip-tree", type = Path, required = True, help = "a checkout of the pip branch")
    make.add_argument("--output", type = Path, required = True)
    make.add_argument("--ref", default = "refs/heads/main")
    send = commands.add_parser("submit", help = "send a snapshot to GitHub")
    send.add_argument("snapshot", type = Path)
    args = parser.parse_args(argv)

    if args.command == "build":
        data = build(REPO_ROOT, args.pip_tree, _head(), args.ref, repository)
        args.output.write_text(json.dumps(data, indent = 1), encoding = "utf-8")
        for name, item in data["manifests"].items():
            print(f"{len(item['resolved']):5d}  {name}")
        return 0
    data = json.loads(args.snapshot.read_text(encoding = "utf-8"))
    problem = refusal(data)
    if problem:
        print(f"::error::snapshot not sent, the last one stays: {problem}")
        return 1
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        print("::error::GITHUB_TOKEN is not set")
        return 1
    print(submit(data, repository, token))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
