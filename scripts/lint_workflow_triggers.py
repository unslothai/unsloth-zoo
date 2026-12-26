#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Refuse dangerous GitHub Actions trigger patterns at PR time.

1.  `pull_request_target` -- runs a fork's workflow YAML against the BASE
    repo's secrets/permissions, letting the fork inject code into the base
    context. No safe use for public projects; use `pull_request` instead.

2.  `workflow_run` chained to a PR-triggered workflow -- same trust-boundary
    problem one hop later: a PR can poison artifacts/caches that the
    elevated-permission run then consumes.

3.  Shared cache keys between PR-triggered and publish/release/push
    workflows -- a fork PR can poison the cache the release run restores.
    Keys must be partitioned so secrets-holding workflows never read what a
    PR can write.

Exit codes: 0 = no findings; 1 = findings (stderr lists each with file path).

Run from repo root:
    python3 scripts/lint_workflow_triggers.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path, PurePosixPath

try:
    import yaml
except ImportError:
    print(
        "ERROR: PyYAML is required. Install with 'pip install pyyaml'", file = sys.stderr
    )
    sys.exit(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
ENC = "utf-8"

DEFAULT_WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

BANNED_TRIGGERS: tuple[str, ...] = ("pull_request_target",)
RESTRICTED_TRIGGERS: tuple[str, ...] = ("workflow_run",)
PUBLISH_WORKFLOW_NAMES: tuple[str, ...] = ("release-desktop.yml",)


def _normalise_on(on_field):
    if isinstance(on_field, str):
        return {on_field}
    if isinstance(on_field, list):
        return set(on_field)
    if isinstance(on_field, dict):
        return set(on_field.keys())
    return set()


def _load_workflow(path: Path):
    try:
        return yaml.safe_load(path.read_text())
    except Exception as exc:
        print(f"ERROR: failed to parse {path}: {exc}", file = sys.stderr)
        sys.exit(2)


def _mappings(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _mappings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _mappings(item)


def _parse(path: Path):
    try:
        return yaml.safe_load(path.read_text(ENC))
    except Exception:
        return None


def _extract_cache_keys(path: Path) -> list[str]:
    """Parse the YAML; text scanning misses `uses :` and flow style, which is a bypass."""
    doc = _parse(path)
    keys: list[str] = []
    for mapping in _mappings(doc):
        value = mapping.get("key")
        if isinstance(value, (str, int, float)):
            text = str(value).strip()
            if text:
                keys.append(text)
    return keys


def _extract_restore_key_prefixes(path: Path) -> list[str]:
    doc = _parse(path)
    prefixes: list[str] = []
    for mapping in _mappings(doc):
        value = mapping.get("restore-keys")
        if isinstance(value, str):
            prefixes.extend(line.strip() for line in value.splitlines())
        elif isinstance(value, list):
            prefixes.extend(str(item).strip() for item in value)
    return [p for p in prefixes if p]


def _local_uses(path: Path) -> list[str]:
    doc = _parse(path)
    out: list[str] = []
    for mapping in _mappings(doc):
        value = mapping.get("uses")
        if isinstance(value, str) and value.strip().startswith("./"):
            out.append(value.strip())
    return out


def _call_sites(path: Path, target: str) -> list[dict]:
    doc = _parse(path)
    sites: list = []
    jobs = doc.get("jobs") if isinstance(doc, dict) else None
    scoped = (
        [(str(jid), job) for jid, job in jobs.items()]
        if isinstance(jobs, dict)
        else [("", doc)]
    )
    for job_id, container in scoped:
      for mapping in _mappings(container):
        value = mapping.get("uses")
        if not isinstance(value, str):
            continue
        ref = value.strip()
        if not ref.startswith("./"):
            continue
        # Compare the full local ref: a/cache and b/cache share a last component.
        full = ref[2:].rstrip("/") if ref.startswith("./") else ref.rstrip("/")
        segments = full.split("/")
        if ".github" in segments[1:]:
            full = "/".join(segments[segments.index(".github"):])
        if "/" in target:
            if full != target and PurePosixPath(full).parent.as_posix() != target:
                continue
        else:
            stem = full.split("/")[-1]
            if stem != target and PurePosixPath(stem).stem != PurePosixPath(target).stem:
                continue
        with_ = mapping.get("with")
        # A delegated value names a step in the caller's job, not the target's.
        sites.append((
            with_ if isinstance(with_, dict) else {},
            (path.as_posix(), job_id),
        ))
    return sites



_STEP_OUTPUT = re.compile(
    r"\$\{\{\s*steps\.([A-Za-z_][\w-]*)\.outputs\.([A-Za-z_][\w-]*)\s*\}\}"
)

_CACHE_STEP_OUTPUTS = frozenset({"cache-primary-key", "cache-matched-key", "key"})


def _recovered_outputs(text: str) -> set:
    assigned: dict = {}
    for line in text.splitlines():
        stripped = line.split("#", 1)[0].strip()
        for name, value in re.findall(
            r"^([A-Za-z_]\w*)=[\"']?([^\"'\n]*)", stripped
        ):
            head = value.split("$", 1)[0]
            if head and "%" not in head:
                assigned[name] = head

    def _head(value: str) -> str:
        expanded = re.sub(
            r"\$\{?([A-Za-z_]\w*)\}?",
            lambda m: assigned.get(m.group(1), "$"),
            value,
        )
        return expanded.split("$", 1)[0]

    found: set = set()
    for line in text.splitlines():
        stripped = line.split("#", 1)[0]
        if "GITHUB_OUTPUT" not in stripped:
            continue
        for name, value in re.findall(
            r"\b([A-Za-z_][\w-]*)=([^\s'\"]*)", stripped
        ):
            if not value or "%" in value:
                continue
            if _head(value):
                found.add(name)
    return found




_CACHE_KEY_OUTPUTS = ("cache-primary-key", "cache-matched-key", "key")




def _cache_withs(node):
    """Only cache steps and local ./ actions; other `key` inputs are not cache keys."""
    for mapping in _mappings(node):
        uses = str(mapping.get("uses") or "").strip()
        if not uses:
            continue
        with_ = mapping.get("with")
        if not isinstance(with_, dict):
            continue
        action = uses.split("@")[0].casefold()
        if action.startswith("actions/cache") or uses.startswith("./"):
            yield with_


def _scoped_cache_keys(path: Path) -> list:
    """Step ids are per job: ${{ steps.probe.outputs.key }} means this job's probe."""
    doc = _parse(path)
    out = []
    jobs = doc.get("jobs") if isinstance(doc, dict) else None
    if isinstance(jobs, dict):
        for job_id, job in jobs.items():
            for mapping in _cache_withs(job):
                key = mapping.get("key")
                if key is not None and not isinstance(key, (dict, list)):
                    # Stringify, or int keys vanish and hide collisions.
                    out.append((str(job_id), str(key)))
        return out
    for mapping in _cache_withs(doc):
        key = mapping.get("key")
        if key is not None and not isinstance(key, (dict, list)):
            out.append(("", str(key)))
    return out


def _producer_steps(path: Path) -> dict:
    """Per step: one readable echo 'key=safe-key' >> "$GITHUB_OUTPUT" must not vouch for another."""
    out: dict = {}
    doc = _parse(path)
    jobs = doc.get("jobs") if isinstance(doc, dict) else None
    scopes = []
    if isinstance(jobs, dict):
        scopes = [(str(jid), job) for jid, job in jobs.items()]
    else:
        scopes = [("", doc)]
    for job_id, scope in scopes:
      for mapping in _mappings(scope):
        step_id = mapping.get("id")
        if not isinstance(step_id, str):
            continue
        ident = (path.as_posix(), job_id, step_id)
        with_ = mapping.get("with")
        uses_value = str(mapping.get("uses") or "")
        if (
            isinstance(with_, dict)
            and with_.get("key") is not None
            and uses_value.strip().split("@")[0].casefold().startswith("actions/cache")
        ):
            out[ident] = set(_CACHE_STEP_OUTPUTS)
            continue
        body = mapping.get("run")
        if isinstance(body, str):
            out[ident] = _recovered_outputs(body)
            continue
        uses = mapping.get("uses")
        if not isinstance(uses, str) or not uses.strip().startswith("./"):
            continue
        root = path.parent
        for parent in path.parents:
            if parent.name == ".github":
                root = parent.parent
                break
        candidates = []
        for target in _local_ref_candidates(uses, root):
            candidates += [target / "action.yml", target / "action.yaml", target]
        for candidate in candidates:
            if not candidate.is_file():
                continue
            text = candidate.read_text(ENC)
            out[ident] = _local_action_outputs(candidate, text)
            break
    return out



def _local_action_outputs(action: Path, text: str) -> set:
    doc = _parse(action)
    outputs = doc.get("outputs") if isinstance(doc, dict) else None
    inner = _producer_steps(action)
    inner_by_id: dict = {}
    for ident, names in inner.items():
        inner_by_id.setdefault(ident[2], set()).update(names)
    if isinstance(outputs, dict):
        recovered: set = set()
        for name, spec in outputs.items():
            value = spec.get("value") if isinstance(spec, dict) else None
            match = _STEP_OUTPUT.search(str(value or ""))
            if match is None:
                if _recovered_outputs(text) or _extract_cache_keys(action):
                    recovered.add(str(name))
                continue
            if match.group(2) in inner_by_id.get(match.group(1), set()):
                recovered.add(str(name))
        return recovered
    return set(_CACHE_STEP_OUTPUTS) if (
        _extract_cache_keys(action) or _recovered_outputs(text)
    ) else set()


def _delegation_is_read(expression: str, producers: dict, scope = None) -> bool:
    match = _STEP_OUTPUT.search(expression or "")
    if match is None:
        return False
    step_id, output = match.group(1), match.group(2)
    if scope is not None:
        return output in producers.get((scope[0], scope[1], step_id), set())
    seen = [names for ident, names in producers.items() if ident[2] == step_id]
    return bool(seen) and all(output in names for names in seen)


def _resolved_inputs(caller_paths: list, target: str, _depth: int = 0) -> dict:
    """key: ${{ steps.pip-cache.outputs.key }} is delegation; name: ${{ matrix.cache_name }} is unresolved."""
    values: dict = {}
    sites: list = []
    for pth in caller_paths:
        sites.extend(_call_sites(pth, target))
    if not sites:
        return {}
    # Collect all input names first, or a call omitting one may go uncounted.
    names = {str(name) for site, _scope in sites for name in site}
    forwarded_inputs: dict = {}
    for name in names:
        literals: set = set()
        delegated: set = set()
        omitted = 0
        dynamic = 0
        for site, site_scope in sites:
            if name not in site:
                omitted += 1
                continue
            literal = str(site[name]).strip().strip("'\"")
            if re.fullmatch(r"[A-Za-z0-9][\w.-]*", literal):
                literals.add(literal)
            elif _DELEGATED_KEY.fullmatch(literal):
                delegated.add((literal, site_scope))
            else:
                forwarded = _INPUT_KEY.fullmatch(literal)
                if forwarded is not None and site_scope is not None:
                    # A wrapper's name: ${{ inputs.name }} resolves from its own callers, so is not dynamic.
                    forwarded_inputs.setdefault(name, set()).add(
                        (forwarded.group(1), site_scope)
                    )
                    continue
                dynamic += 1
        for wrapper_input, wrapper_scope in forwarded_inputs.get(name, ()):
            outer = (
                {}
                if _depth
                else _resolved_inputs(
                    caller_paths, _target_name(Path(wrapper_scope[0])), _depth + 1
                )
            ).get(wrapper_input)
            if outer and outer[1] and outer[0]:
                literals |= outer[0]
            else:
                dynamic += 1
        values[name] = (
            literals, dynamic == 0 and omitted == 0, omitted, dynamic, delegated,
        )
    return values


def _literal_prefix(key: str) -> str:
    return re.split(r"\$\{\{", key, maxsplit = 1)[0].strip().strip("'\"")


_RUNNER_OS_VALUES = ("Linux", "Windows", "macOS")
_RUNNER_OS_EXPR = re.compile(r"\$\{\{\s*runner\.os\s*\}\}")

_DELEGATED_KEY = re.compile(r"\$\{\{\s*(steps|needs)\.[^}]*\}\}")

# inputs.X is not delegation: resolve it against call sites.
_INPUT_KEY = re.compile(r"\$\{\{\s*inputs\.([A-Za-z_][\w-]*)\s*\}\}")


def _prefix_candidates(key: str) -> list[str]:
    """Expand runner.os, or ${{ runner.os }}-shared-abc has no literal head."""
    keys = [_RUNNER_OS_EXPR.sub(v, key) for v in _RUNNER_OS_VALUES] if _RUNNER_OS_EXPR.search(key) else [key]
    return [h for h in (_literal_prefix(k) for k in keys) if h]


def _is_truncated(key: str) -> bool:
    keys = [_RUNNER_OS_EXPR.sub(v, key) for v in _RUNNER_OS_VALUES] if _RUNNER_OS_EXPR.search(key) else [key]
    return any("${{" in k for k in keys)

def _prefix_compatible(pr_head: str, publish_prefix: str, truncated: bool = True) -> bool:
    """Only a truncated head (pip-v2-${{ runner.os }}-abc) can be reached by a longer prefix."""
    if pr_head.startswith(publish_prefix):
        return True
    return truncated and publish_prefix.startswith(pr_head)


def _shell_output_keys(text: str) -> list:
    out = []
    for line in text.splitlines():
        # A commented-out echo must not make an unreadable producer look readable.
        stripped = line.split("#", 1)[0]
        if "GITHUB_OUTPUT" not in stripped:
            continue
        for value in re.findall(r"\bkey=([A-Za-z0-9][A-Za-z0-9._-]*)", stripped):
            if "$" not in value and value not in out:
                out.append(value)
    return out


def _shell_built_key_prefixes(
    text: str, inputs: set | None = None, all_literal: bool = True,
) -> list[str]:
    """Shell-built key heads are hidden behind ${{ steps.probe.outputs.key }}."""
    heads: list[str] = []
    if "GITHUB_OUTPUT" not in text:
        return []
    pattern = re.compile(
        r"""(?:^|[\s;(])(?:[A-Za-z_]*_)?(?:key|prefix|KEY|PREFIX)\s*=\s*["']?"""
        r"""([A-Za-z0-9][A-Za-z0-9._-]*?-)(?=\$|\{)""",
        re.M,
    )
    for m in pattern.finditer(text):
        heads.append(m.group(1))
    for m in re.finditer(
        r"""echo\s+["']?(?:key|prefix)=([A-Za-z0-9][A-Za-z0-9._-]*?-)(?=\$|\{)""", text
    ):
        heads.append(m.group(1))
    for value in sorted(inputs or ()):
        substituted = re.sub(
            r"\$\{\s*[\w-]+\s*\}|\$\{\{\s*inputs\.[\w-]+\s*\}\}", value, text
        )
        for found in pattern.findall(substituted) + re.findall(
            r"""echo\s+["']?(?:key|prefix)=([A-Za-z0-9][A-Za-z0-9._-]*?-)(?=\$|\{)""",
            substituted,
        ):
            if found not in heads:
                heads.append(found)
    if inputs and all_literal:
        return [f"{h}{v}-" for h in heads for v in sorted(inputs)] + [
            h for h in heads if any(h.startswith(v) for v in inputs)
        ]
    # Keep the broad head too, or an unresolved caller's namespace is dropped.
    return heads + [f"{h}{v}-" for h in heads for v in sorted(inputs or ())]






def _target_name(path: Path) -> str:
    directory = path.parent if path.name.startswith("action.") else path
    for parent in path.parents:
        if parent.name == ".github":
            try:
                return directory.relative_to(parent.parent).as_posix()
            except ValueError:
                break
    return directory.name


def _namespaces_by_target(callers: list, targets: list) -> dict:
    out: dict = {}
    for target in targets:
        resolved = _resolved_inputs(callers, _target_name(target))
        # A declared default settles only an omission, not an explicit unexpandable value.
        for field, value in _declared_defaults(target).items():
            entry = resolved.get(field, (set(), True, 0, 0, set()))
            vals, _ok, _omitted, dynamic, delegated = entry
            resolved[field] = (vals | {value}, dynamic == 0, 0, dynamic, delegated)
        out[target] = {f: (p[0], p[1], p[4]) for f, p in resolved.items()}
    return out


def _expand_key(
    key: str, namespaces: dict, producers: dict | None = None, scope = None,
) -> tuple:
    """key: prefix-${{ inputs.name }} with name: shared gives prefix-shared."""
    out = {key.strip()}
    complete = True
    delegated_inputs: set = set()
    for _ in range(6):
        nxt: set = set()
        changed = False
        for k in out:
            match = _INPUT_KEY.search(k)
            if match is None:
                nxt.add(k)
                continue
            entry = namespaces.get(match.group(1), (set(), False, set()))
            values, resolved = entry[0], entry[1]
            delegated = entry[2] if len(entry) > 2 else set()
            if not values:
                nxt.add(k)
                # Resolved without literals means all call sites delegate, so producers must be readable.
                readable = bool(delegated) and all(
                    _delegation_is_read(expr, producers or {}, expr_scope)
                    for expr, expr_scope in delegated
                )
                if resolved and readable:
                    delegated_inputs.add(match.group(1))
                else:
                    complete = False
                continue
            changed = True
            if not resolved:
                # Keep the raw expression, or an unexpandable caller is silently dropped.
                complete = False
                nxt.add(k)
            for value in sorted(values):
                nxt.add(k[: match.start()] + value + k[match.end() :])
        out = nxt
        if not changed:
            break
    expanded: set = set()
    for k in out:
        if _RUNNER_OS_EXPR.search(k):
            expanded.update(_RUNNER_OS_EXPR.sub(v, k) for v in _RUNNER_OS_VALUES)
        else:
            expanded.add(k)
    for k in expanded:
        residue = k
        for name in delegated_inputs:
            residue = re.sub(
                r"\$\{\{\s*inputs\." + re.escape(name) + r"\s*\}\}", "", residue
            )
        if "${{" in residue:
            complete = False
            break
    return sorted(expanded), complete


def _input_namespaces(callers: list, targets: list) -> dict:
    """Merges values across targets, so it is wrong for exact key comparison."""
    merged: dict = {}
    for target in targets:
        resolved = _resolved_inputs(callers, _target_name(target))
        defaults = _declared_defaults(target)
        for field, value in defaults.items():
            entry = resolved.get(field, (set(), True, 0, 0, set()))
            vals, _ok, _omitted, dynamic = entry[0], entry[1], entry[2], entry[3]
            resolved[field] = (vals | {value}, dynamic == 0, 0, dynamic, entry[4])
        for field, pair in resolved.items():
            vals, ok = merged.get(field, (set(), True))
            merged[field] = (vals | pair[0], ok and pair[1])
    return merged


def _expand_input_key(key: str, namespaces: dict) -> list[str]:
    """Compare a caller's cache_key: shared-key as that literal on both sides."""
    match = _INPUT_KEY.fullmatch(key.strip())
    if match is None:
        return [key]
    values, resolved = namespaces.get(match.group(1), (set(), False))
    if not values:
        return [key]
    # Keep the expression beside literals, or callers passing matrix values are hidden.
    return sorted(values) if resolved else sorted(values) + [key]


def _declared_defaults(path: Path) -> dict:
    doc = _parse(path)
    out: dict = {}
    if not isinstance(doc, dict):
        return out
    declared = doc.get("inputs")
    if not isinstance(declared, dict):
        on = doc.get(True) if True in doc else doc.get("on")
        call = on.get("workflow_call") if isinstance(on, dict) else None
        declared = call.get("inputs") if isinstance(call, dict) else None
    if isinstance(declared, dict):
        for name, spec in declared.items():
            if isinstance(spec, dict) and spec.get("default") is not None:
                out[str(name)] = str(spec["default"])
    return out


def _local_ref_candidates(ref: str, root: Path) -> list:
    ref = ref.strip()
    if ref.startswith("./"):
        ref = ref[2:]
    ref = ref.rstrip("/")
    out = [root / ref]
    parts = ref.split("/")
    if ".github" in parts[1:]:
        out.append(root / "/".join(parts[parts.index(".github"):]))
    return out


def _pr_reachable_action_dirs(workflows_dir: Path, pr_paths: list) -> set:
    """PR-reachable only: all of .github/actions would count publish-only composites."""
    root = workflows_dir.parent
    dirs: set = set()
    seen: set = set()
    queue = [pth for pth in pr_paths]
    while queue:
        pth = queue.pop()
        if pth in seen:
            continue
        seen.add(pth)
        for ref in _local_uses(pth):
            for cand in _local_ref_candidates(ref, root.parent):
                if cand.is_file() and cand.suffix in (".yml", ".yaml"):
                    dirs.add(cand)
                    queue.append(cand)
                    break
                found = False
                for action in (cand / "action.yml", cand / "action.yaml"):
                    if action.is_file():
                        dirs.add(action)
                        queue.append(action)
                        found = True
                if found:
                    break
    return dirs

def _trigger_set(yaml_doc) -> set[str]:
    on = yaml_doc.get(True)
    if on is None:
        on = yaml_doc.get("on")
    return _normalise_on(on)


def main() -> int:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument(
        "--workflows-dir",
        type = Path,
        default = DEFAULT_WORKFLOWS_DIR,
        help = "Override the workflows directory (used by tests).",
    )
    args = parser.parse_args()
    workflows_dir = args.workflows_dir

    findings: list[str] = []
    workflows = sorted(workflows_dir.glob("*.yml"))
    pr_triggered: list[tuple[Path, list[str]]] = []
    publish_triggered: list[tuple[Path, list[str]]] = []
    publish_restore_prefixes: list[tuple[Path, list[str]]] = []

    for path in workflows:
        doc = _load_workflow(path)
        triggers = _trigger_set(doc)

        for t in BANNED_TRIGGERS:
            if t in triggers:
                findings.append(
                    f"{path.name}: BANNED trigger '{t}' (fork PRs "
                    "run in base-repo context). Switch to "
                    "'pull_request' and use a deploy-on-merge workflow for "
                    "any privileged step."
                )

        for t in RESTRICTED_TRIGGERS:
            if t in triggers:
                text = path.read_text()
                if "lint:workflow_triggers-allow-workflow_run" not in text:
                    findings.append(
                        f"{path.name}: RESTRICTED trigger '{t}' requires an "
                        "explicit `# lint:workflow_triggers-allow-workflow_run` "
                        "comment somewhere in the file, with a justification."
                    )

        if "pull_request" in triggers:
            pr_triggered.append((path, _extract_cache_keys(path)))
        is_dispatch_only = "workflow_dispatch" in triggers and not (
            "push" in triggers or "pull_request" in triggers
        )
        if path.name in PUBLISH_WORKFLOW_NAMES or is_dispatch_only:
            publish_triggered.append((path, _extract_cache_keys(path)))
            publish_restore_prefixes.append((path, _extract_restore_key_prefixes(path)))

    pr_workflow_paths = [pth for pth, _ in pr_triggered]
    pr_reachable = sorted(_pr_reachable_action_dirs(workflows_dir, pr_workflow_paths))
    pr_callers = pr_workflow_paths + pr_reachable
    composite_keys: list[str] = []
    shell_built: set = set()
    # A run: step can build the key behind ${{ steps.probe.outputs.key }}.
    shell_literals: set = set()
    for pth in pr_workflow_paths:
        text = pth.read_text(ENC)
        built = _shell_built_key_prefixes(text)
        composite_keys.extend(built)
        shell_built.update(built)
        shell_literals.update(_shell_output_keys(text))
    for action_path in pr_reachable:
        composite_keys.extend(_extract_cache_keys(action_path))
        resolved = _resolved_inputs(pr_callers, _target_name(action_path))
        names, all_literal = resolved.get("name", (set(), False))[:2]
        built = _shell_built_key_prefixes(action_path.read_text(ENC), names, all_literal)
        composite_keys.extend(built)
        shell_literals.update(_shell_output_keys(action_path.read_text(ENC)))
        shell_built.update(built)

    for action_path in sorted(
        _pr_reachable_action_dirs(workflows_dir, [pth for pth, _ in publish_triggered])
    ):
        publish_triggered.append((action_path, _extract_cache_keys(action_path)))
        publish_restore_prefixes.append(
            (action_path, _extract_restore_key_prefixes(action_path))
        )

    input_namespaces = _input_namespaces(pr_callers, pr_reachable)
    publish_callers = [pth for pth, _ in publish_triggered]
    publish_reachable = sorted(
        _pr_reachable_action_dirs(workflows_dir, publish_callers)
    )
    publish_namespaces = _input_namespaces(publish_callers, publish_reachable)
    # Publish shell also builds keys, read back as ${{ steps.probe.outputs.key }}.
    publish_shell: set = set()
    pub_scope_list: dict = {}
    for pth in publish_callers + publish_reachable:
        for jid, key in _scoped_cache_keys(pth):
            pub_scope_list.setdefault((pth.as_posix(), key), []).append(
                (pth.as_posix(), jid)
            )
        text = pth.read_text(ENC)
        publish_shell.update(_shell_built_key_prefixes(text))
        publish_shell.update(_shell_output_keys(text))
    publish_producers: dict = {}
    for pth in publish_callers + publish_reachable:
        publish_producers.update(_producer_steps(pth))
    pr_by_target = _namespaces_by_target(pr_callers, pr_reachable)
    publish_by_target = _namespaces_by_target(publish_callers, publish_reachable)

    # pr_sites entries are (input namespace, key, scope).
    pr_sites = [
        ({}, k, (pth.as_posix(), jid))
        for pth, _keys in pr_triggered
        for jid, k in _scoped_cache_keys(pth)
    ]
    # Composite YAML keys need their target's inputs, so they are added below.
    pr_sites += [({}, k, None) for k in sorted(shell_built | shell_literals)]
    for target, namespace in pr_by_target.items():
        pr_sites += [
            (namespace, k, (target.as_posix(), jid))
            for jid, k in _scoped_cache_keys(target)
        ]

    pr_keys: set = set()
    pr_undecided: list = []
    pr_producers: dict = {}
    for pth in pr_workflow_paths + list(pr_reachable):
        pr_producers.update(_producer_steps(pth))
    for namespace, key, scope in pr_sites:
        literals, complete = _expand_key(key, namespace, pr_producers, scope)
        pr_keys.update(k for k in literals if "${{" not in k)
        # ${{ steps.probe.outputs.key }} is not undecided when its producer step was read.
        if not complete and not (
            _DELEGATED_KEY.fullmatch(key.strip())
            and _delegation_is_read(key.strip(), pr_producers, scope)
        ):
            pr_undecided.append((key, _prefix_candidates(key)))
    pr_raw_unresolved = {raw.strip() for raw, _heads in pr_undecided}

    for pub_path, pub_keys in publish_triggered:
        # No merged-namespace fallback: a workflow_dispatch input is user-controlled and must stay undecided.
        pub_ns = publish_by_target.get(pub_path, {})
        for raw in pub_keys:
            # Prefer a scope with an unread producer: the key is settled only if all are.
            scopes = pub_scope_list.get((pub_path.as_posix(), raw)) or [None]
            pub_scope = next(
                (
                    sc
                    for sc in scopes
                    if sc is None
                    or not _DELEGATED_KEY.fullmatch(raw.strip())
                    or not _delegation_is_read(raw.strip(), publish_producers, sc)
                ),
                scopes[0],
            )
            literals, complete = _expand_key(
                raw, pub_ns, publish_producers, pub_scope
            )
            if _DELEGATED_KEY.fullmatch(raw.strip()):
                read = _delegation_is_read(
                    raw.strip(), publish_producers, pub_scope
                )
                literals = sorted(publish_shell) if read else [raw.strip()]
                complete = read
            if not complete and raw.strip() in pr_raw_unresolved:
                findings.append(
                    f"{pub_path.name}: cache key {raw.strip()!r} is spelled identically "
                    "in a PR-triggered workflow. Neither value can be resolved here, "
                    "but two identical keys resolve identically at run time, so a fork "
                    "PR could write the entry this workflow restores. Add a unique "
                    "suffix (e.g. '-publish-only')."
                )
                continue
            for k in literals:
                if k in pr_keys:
                    findings.append(
                        f"{pub_path.name}: cache key {k!r} is also declared in a "
                        "PR-triggered workflow. A fork PR could poison this cache "
                        "and the publish workflow would restore it on next run. "
                        "Add a unique suffix (e.g. '-publish-only') to partition "
                        "the namespaces."
                    )
                    continue
                if "${{" in k:
                    if _DELEGATED_KEY.fullmatch(k.strip()) and _delegation_is_read(
                        k.strip(), publish_producers, pub_scope
                    ):
                        continue
                    # Fail closed: with no literal head, every PR key is a candidate.
                    heads = [h for h in _prefix_candidates(k) if h]
                    reported = False
                    for literal in sorted(pr_keys):
                        if not heads or any(literal.startswith(h) for h in heads):
                            findings.append(
                                f"{pub_path.name}: cache key {k!r} cannot be shown not "
                                f"to collide with the PR-written key {literal!r}, "
                                "because this check cannot resolve the publish key's "
                                "value. Give it a unique suffix (e.g. "
                                "'-publish-only'), or make it literal."
                            )
                            reported = True
                            break
                    if reported:
                        continue
                    for raw_pr, pr_heads in pr_undecided:
                        fixed = [h for h in pr_heads if h]
                        if (
                            not heads
                            or not fixed
                            or any(
                                h.startswith(f) or f.startswith(h)
                                for h in heads
                                for f in fixed
                            )
                        ):
                            findings.append(
                                f"{pub_path.name}: cache key {k!r} and the PR-reachable "
                                f"key {raw_pr!r} can both resolve to the same value, "
                                "and neither can be resolved here. Give the publish key "
                                "a unique suffix (e.g. '-publish-only'), or make one of "
                                "them literal."
                            )
                            break
                    continue
                # Fail closed: an unsettled PR key may equal this publish key.
                for raw_pr, heads in pr_undecided:
                    fixed = [h for h in heads if h]
                    if not fixed or any(k.startswith(h) for h in fixed):
                        findings.append(
                            f"{pub_path.name}: cache key {k!r} cannot be shown not to "
                            f"collide with the PR-reachable key {raw_pr!r}, whose value "
                            "this check cannot resolve. Give the publish key a unique "
                            "suffix (e.g. '-publish-only'), or make the PR key literal."
                        )
                        break

    pr_heads: set = set()
    truncated_heads: set = set()
    undecidable_pr_keys: list[str] = []
    for k in list(pr_keys) + composite_keys:
        cands = _prefix_candidates(k)
        if cands:
            pr_heads.update(cands)
            if _is_truncated(k) or k in shell_built:
                truncated_heads.update(cands)
        elif _INPUT_KEY.fullmatch(k.strip()):
            # key: ${{ inputs.cache_key }} is decided by callers, e.g. cache_key: shared-abc.
            field = _INPUT_KEY.fullmatch(k.strip()).group(1)
            vals, resolved = input_namespaces.get(field, (set(), False))
            heads = [h for v in sorted(vals) for h in _prefix_candidates(v)]
            pr_heads.update(heads)
            truncated_heads.update(h for v in sorted(vals) if _is_truncated(v)
                                   for h in _prefix_candidates(v))
            if not resolved:
                # Resolved without literals is delegation: key: ${{ steps.pip-cache.outputs.key }}.
                undecidable_pr_keys.append(k)
        elif _DELEGATED_KEY.fullmatch(k.strip()):
            # key: ${{ steps.pip-cache.outputs.key }} is delegation; its prefix is collected above.
            continue
        else:
            undecidable_pr_keys.append(k)

    for pub_path, prefixes in publish_restore_prefixes:
        for prefix in prefixes:
            # Expand first: prefix-${{ inputs.name }}- with name: publish must not shrink to prefix-.
            prefix_ns = publish_by_target.get(pub_path, {})
            expanded_prefixes, _ok = _expand_key(prefix, prefix_ns)
            pub_heads = [
                head
                for candidate in expanded_prefixes
                for head in _prefix_candidates(candidate)
            ]
            if not pub_heads:
                findings.append(
                    f"{pub_path.name}: restore-keys entry {prefix!r} begins with an "
                    "expression, so what it can restore is not decidable here. Give it a "
                    "literal prefix."
                )
                continue
            for pub_head in pub_heads:
                hit = next(
                    (
                        h
                        for h in sorted(pr_heads)
                        if _prefix_compatible(h, pub_head, h in truncated_heads)
                    ),
                    None,
                )
                if hit is not None:
                    findings.append(
                        f"{pub_path.name}: restore-keys prefix {pub_head!r} matches "
                        f"{hit!r}, a cache key namespace a PR-triggered workflow writes. "
                        "A prefix restore takes the newest matching entry, so this "
                        "publish workflow could adopt a cache a pull request produced "
                        "even though no key is equal. Partition the namespaces, or drop "
                        "the restore-keys fallback on the publish side."
                    )
                    break
            else:
                for k in undecidable_pr_keys:
                    findings.append(
                        f"{pub_path.name}: restore-keys prefix {prefix!r} cannot be "
                        f"compared against PR cache key {k!r}, which begins with an "
                        "expression this check cannot expand, so whether the prefix "
                        "reaches that namespace is undecidable. Give the PR key a "
                        "literal prefix."
                    )
                    break

    if findings:
        print(
            "Workflow trigger lint failed with the following issues:", file = sys.stderr
        )
        for f in findings:
            print(f"  - {f}", file = sys.stderr)
        return 1

    print(
        f"OK: scanned {len(workflows)} workflow file(s); "
        f"no pull_request_target, no unjustified workflow_run, "
        f"no PR/publish cache-key collision."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
