# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Defence-in-depth malware scan of the downloaded llama.cpp converter; evadable, no substitute for pinning."""

import ast
import logging
import os
import re
import threading
import string
from dataclasses import dataclass

__all__ = [
    "CRITICAL",
    "HIGH",
    "ConverterScanError",
    "ConverterScanFinding",
    "RE_ARGPARSE_DEFAULT",
    "VENDORED_PATTERNS",
    "PATTERNS_NOT_VENDORED",
    "scan_converter_source",
    "scan_is_disabled",
    "scan_is_strict",
    "warn_on_suspicious_converter",
]

logger = logging.getLogger(__name__)

CRITICAL = "CRITICAL"
HIGH = "HIGH"

# Read per call so a caller can flip them between exports.
ENV_DISABLE_SCAN = "UNSLOTH_DISABLE_CONVERTER_SCAN"
ENV_STRICT_SCAN = "UNSLOTH_CONVERTER_SCAN_STRICT"

# Caps the scanned text so it cannot make the DOTALL patterns quadratic.
MAX_SCAN_BYTES = 8 * 1024 * 1024


# Byte-pinned to scripts/scan_packages.py by a test: change a pattern there first, then copy it here.

RE_SUBPROCESS = re.compile(
    r"\bsubprocess\s*\.\s*(Popen|call|run|check_call|check_output)\b"
    r"|\bos\s*\.\s*(system|popen|exec[lv]p?e?)\b",
)

RE_BASE64 = re.compile(
    r"\bbase64\s*\.\s*(b64decode|decodebytes|b32decode|b16decode)\b"
    r"|\bcodecs\s*\.\s*decode\b",
)

RE_EXEC_EVAL = re.compile(r"\b(exec|eval)\s*\(")

# Excludes urllib.parse, which is pure string manipulation.
RE_NETWORK = re.compile(
    r"\burllib\.request\b"
    r"|\burlopen\s*\("
    r"|\brequests\s*\.\s*(get|post|put|patch|delete|head|Session)\b"
    r"|\bhttpx\s*\.\s*(get|post|put|patch|delete|Client|AsyncClient)\b"
    r"|\bsocket\s*\.\s*(socket|create_connection)\b"
    r"|\bhttp\.client\b"
    r"|\bhttp\.server\b",
)

# Hosts a converter legitimately talks to.
MODEL_HUB_HOSTS = frozenset(("huggingface.co", "hf.co"))

RE_URL_SCHEME = re.compile(r"https?://", re.IGNORECASE)
RE_AUTHORITY_END = re.compile(r"[/?#]")

# How far back a scheme can reach from its separator.
MAX_SCHEME = 12
RE_HOSTNAME = re.compile(r"^[A-Za-z0-9.\-]+(?::[0-9]+)?$")
# A URL whose authority is already over: what follows cannot change the host.
RE_AUTHORITY_CLOSED = re.compile(r"https?://[^/?#]*[/?#]", re.IGNORECASE)


# socket and http.client name a bare host, so a hub URL elsewhere in the file cannot vouch for them.
RE_UNVOUCHABLE_NETWORK = re.compile(
    r"\bsocket\s*\.\s*(?:socket|create_connection)\b"
    r"|\bhttp\.(?:client|server)\b"
    r"|\burllib\.request\b"
    r"|\burlopen\s*\(",
)


# These can build "https://evil.example" with no URL literal in the source.
RE_UNVOUCHABLE_STRING_BUILD = re.compile(
    r"\bfromhex\s*\("
    r"|\bunhexlify\s*\("
    r"|\bmaketrans\s*\("
    r"|\.translate\s*\("
    r"|\.to_bytes\s*\("
    r"|\bcodecs\s*\.\s*(?:decode|encode)\b"
    r"|\bbase64\s*\.\s*\w+\s*\("
    # urlparse is deliberately absent: upstream's utility.py parses URLs with it.
    r"|\bunquote(?:_plus|_to_bytes)?\s*\(",
)


# The allowance is for a token-authenticated read from the hub.
HUB_TOKEN_ENV_NAMES = frozenset((
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN",
))

# `request`, `send` and `stream` can write, and their method argument need not be a literal.
WRITE_METHODS = frozenset((
    "post", "put", "patch", "delete", "request", "send", "stream",
))

# Bare names left by an alias or a from-import, which _env_reads does not inspect.
ENV_ALIAS_NAMES = frozenset(("environ", "getenv", "environb", "getenvb"))

# Introspection is the only way a docstring becomes a value.
DOCSTRING_READERS = frozenset((
    "__doc__", "vars", "__dict__", "inspect", "pydoc", "getdoc", "help",
    "__getattribute__",
))

RE_WHOLE_ENV = re.compile(
    r"\bos\.environ\s*\.\s*copy\s*\("
    r"|\bdict\s*\(\s*os\.environ\s*\)"
    r"|\bos\.environ\.items\s*\(",
)


def _is_os_environ(node):
    return isinstance(node, ast.Attribute) and node.attr == "environ"


def _env_reads(tree):
    """`(names, dynamic)` for the environment this file reads by name."""
    names, dynamic = set(), False
    environs = {
        id(node) for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "environ"
    }
    accounted = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and _is_os_environ(node.value):
            accounted.add(id(node.value))
            index = node.slice
            if isinstance(index, ast.Constant) and isinstance(index.value, str):
                names.add(index.value)
            else:
                dynamic = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            func = node.func
            is_env_get = func.attr == "get" and _is_os_environ(func.value)
            is_getenv = func.attr in ("getenv", "getenvb") and (
                (isinstance(func.value, ast.Name) and func.value.id == "os")
                or (isinstance(func.value, ast.Attribute) and func.value.attr == "os")
            )
            if is_env_get:
                accounted.add(id(func.value))
            if func.attr in ("getenv", "getenvb") and not is_getenv:
                # import os as o, then o.getenv("AWS_SECRET_ACCESS_KEY").
                dynamic = True
                continue
            if not (is_env_get or is_getenv):
                continue
            key = node.args[0] if node.args else next(
                (
                    keyword.value for keyword in node.keywords
                    if keyword.arg == "key"
                ),
                None,
            )
            # os.getenvb takes a bytes name, so bytes must count as well as str.
            name = _literal_text(key) if key is not None else None
            if name is not None:
                names.add(name)
            else:
                dynamic = True
    if environs - accounted:
        dynamic = True
    return names, dynamic


def _writes_anything(tree):
    """True if the file merely names a write method."""
    return any(
        (isinstance(node, ast.Attribute) and node.attr in WRITE_METHODS)
        or (isinstance(node, ast.Name) and node.id in WRITE_METHODS)
        # vars(requests)["post"] leaves the method name only as a string.
        or _literal_text(node) in WRITE_METHODS
        or (
            isinstance(node, ast.ImportFrom)
            and any(alias.name in WRITE_METHODS for alias in node.names)
        )
        for node in ast.walk(tree)
    )


SENSITIVE_MODULES = frozenset(("os", "requests", "httpx", "urllib", "socket"))


# urllib.parse is deliberately absent: it is string manipulation, and upstream imports urlparse from it.
UNVOUCHABLE_MODULES = (
    "socket", "http.client", "http.server", "urllib.request",
    "smtplib", "ftplib", "poplib", "imaplib", "nntplib", "telnetlib",
    "xmlrpc.client", "paramiko", "pysftp", "websocket", "websockets",
)

STRING_BUILDER_MODULES = (
    "base64", "binascii", "codecs", "quopri", "uu", "struct",
)
STRING_BUILDER_NAMES = frozenset((
    "b64decode", "b64encode", "b32decode", "b16decode", "b85decode",
    "a85decode", "standard_b64decode", "urlsafe_b64decode", "decodebytes",
    "unhexlify", "hexlify", "decode", "encode",
    "unquote", "unquote_plus", "unquote_to_bytes",
))

# urlparse and urlsplit are deliberately absent: they read a URL rather than build one.
URL_ASSEMBLERS = frozenset((
    "ParseResult", "SplitResult", "ParseResultBytes", "SplitResultBytes",
    "DefragResult", "DefragResultBytes", "geturl",
    # URL objects take their host as a field: httpx.URL(scheme = "https", host = "evil.example").
    "URL", "Url", "URI", "Uri",
))

URL_REWRITE_METHODS = frozenset((
    "copy_with", "copy_set_param", "copy_add_param", "copy_merge_params",
    "with_host", "with_scheme", "with_path", "with_query", "with_port",
    "with_user", "with_password", "with_fragment", "with_netloc",
    "set_host", "set_scheme", "update_query", "_replace",
))

URL_BUILDERS = frozenset((
    "urljoin", "urlunparse", "urlunsplit", "urldefrag",
))


def _dynamic_imports(tree, aliases = None):
    """`(names, unreadable)` for every import spelled as a call."""
    if aliases is None:
        aliases = _call_aliases(tree)
    names, unreadable = set(), False
    for node in ast.walk(tree):
        # builtins.__dict__["__import__"]("smtplib") leaves the importer only as a string.
        if _literal_text(node) in ("__import__", "import_module"):
            return set(), True
        if not isinstance(node, ast.Call):
            continue
        if _called_name(node, aliases) not in ("__import__", "import_module"):
            continue
        text = _literal_text(node.args[0]) if node.args else None
        if text is None or UNKNOWN_PIECE in text:
            unreadable = True
        else:
            names.add(text)
    return names, unreadable


# asyncio is too ordinary to refuse whole, so its bare-host connection APIs are listed by name.
BARE_HOST_APIS = frozenset((
    "open_connection", "open_unix_connection", "create_connection",
    "create_unix_connection", "start_server", "start_unix_server",
    "sock_connect", "create_datagram_endpoint",
))


def _imports_an_unvouchable_api(tree, aliases = None):
    def unvouchable(name):
        return any(
            name == module or name.startswith(module + ".")
            for module in UNVOUCHABLE_MODULES
        )

    dynamic, unreadable = _dynamic_imports(tree, aliases)
    if unreadable or any(unvouchable(name) for name in dynamic):
        return True
    if aliases is None:
        aliases = _call_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _called_name(node, aliases) in BARE_HOST_APIS:
            return True
        if isinstance(node, ast.ImportFrom) and any(
            alias.name in BARE_HOST_APIS for alias in node.names
        ):
            return True
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            # The member counts with its parent: from http import client is http.client.
            if unvouchable(node.module) or any(
                unvouchable(f"{node.module}.{alias.name}") for alias in node.names
            ):
                return True
        elif isinstance(node, ast.Import):
            # import socket as s: the qualified pattern sees no socket. call, so the import itself is checked.
            if any(unvouchable(alias.name) for alias in node.names):
                return True
    return False


def _builds_text_from_numbers(tree):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name) and node.id == "chr"
        ) or (
            isinstance(node, ast.Attribute) and node.attr == "chr"
        ):
            return True
        if not isinstance(node, ast.Call):
            continue
        name = (
            node.func.attr if isinstance(node.func, ast.Attribute)
            else node.func.id if isinstance(node.func, ast.Name) else ""
        )
        if name in ("bytes", "bytearray") and node.args and isinstance(
            node.args[0],
            (ast.List, ast.Tuple, ast.Set, ast.ListComp, ast.SetComp,
             ast.GeneratorExp, ast.DictComp),
        ):
            return True
    return False


def _templates_are_oversized(tree):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("format", "format_map")
            and isinstance(node.func.value, ast.Constant)
            and isinstance(node.func.value.value, str)
            and len(node.func.value.value) > MAX_TEMPLATE
        ):
            return True
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mod)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
            and len(node.left.value) > MAX_TEMPLATE
        ):
            return True
    return False


def _joins_something_unreadable(tree):
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and len(node.args) == 1
            and not node.keywords
        ):
            continue
        if _join_parts(node) is None:
            return True
        if _literal_text(node.func.value) is None:
            # An unreadable separator can hide a URL scheme between two readable pieces.
            return True
    return False


def _call_aliases(tree, assignments = None):
    """`{local name: original name}` for imports and for rebinding assignments."""
    aliases = _import_aliases(tree)
    for name, value in (assignments or _single_assignments(tree)).items():
        if isinstance(value, ast.Name):
            aliases[name] = aliases.get(value.id, value.id)
        elif isinstance(value, ast.Attribute):
            aliases[name] = aliases.get(value.attr, value.attr)
    return aliases


def _called_name(node, aliases):
    name = (
        node.func.attr if isinstance(node.func, ast.Attribute)
        else node.func.id if isinstance(node.func, ast.Name) else ""
    )
    return aliases.get(name, name)


def _import_aliases(tree):
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name.split(".")[-1]
    return aliases


def _imports_a_string_builder(tree, aliases = None):
    def builder_module(name):
        return any(
            name == module or name.startswith(module + ".")
            for module in STRING_BUILDER_MODULES
        )

    def builder_member(node):
        return node.module and any(
            builder_module(f"{node.module}.{alias.name}") for alias in node.names
        )

    dynamic, _ = _dynamic_imports(tree, aliases)
    if any(builder_module(name) for name in dynamic):
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if (node.module and builder_module(node.module)) or builder_member(node):
                return True
            if any(alias.name in STRING_BUILDER_NAMES for alias in node.names):
                return True
        elif isinstance(node, ast.Import):
            if any(builder_module(alias.name) for alias in node.names):
                return True
    return False


def _reaches_through_getattr(tree):
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
        ):
            continue
        name = _literal_text(node.args[1])
        if name is not None:
            if name in WRITE_METHODS or name in ENV_ALIAS_NAMES:
                return True
            continue
        target = node.args[0]
        if isinstance(target, ast.Name) and target.id in SENSITIVE_MODULES:
            return True
        if isinstance(target, ast.Attribute) and target.attr in SENSITIVE_MODULES:
            return True
    return False


def _aliases_the_environment(tree):
    called = {
        id(node.func) for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    return any(
        (isinstance(node, ast.Name) and node.id in ENV_ALIAS_NAMES)
        # vars(os)["environ"] leaves the name only as a string.
        or _literal_text(node) in ENV_ALIAS_NAMES
        or (
            isinstance(node, ast.ImportFrom)
            and any(alias.name in ENV_ALIAS_NAMES for alias in node.names)
        )
        # read_secret = os.getenv keeps no reserved spelling, so the uncalled attribute itself is refused.
        or (
            isinstance(node, ast.Attribute)
            and node.attr in ("getenv", "getenvb", "environb")
            and id(node) not in called
        )
        for node in ast.walk(tree)
    )


# Only %s, %r and %% are folded below, under a mapping key or without one.
RE_UNSAFE_PERCENT = re.compile(r"%(?:\([^)]*\)[^sr%]|(?!\()[^sr%])")

# Stands in for a piece of a string this cannot read.
UNKNOWN_PIECE = "\x00"

# Passes over the tree allowed to settle which names carry a URL.
MAX_CARRIER_PASSES = 16

MAX_FOLDED_JOIN = 1 << 20


MAX_TEMPLATE = 1 << 16


class _FoldBudgetExceeded(Exception):
    """Raised when one allowance decision has folded more text than it may."""


MAX_TOTAL_FOLD = 32 * MAX_FOLDED_JOIN

# Per thread: a shared counter would let one export clear or inflate another's budget.
_fold_state = threading.local()


def _charge_fold(text):
    budget = getattr(_fold_state, "budget", None)
    if budget is None or text is None:
        return text
    budget -= len(text)
    _fold_state.budget = budget
    if budget < 0:
        raise _FoldBudgetExceeded("folded more text than one decision may")
    return text


def _fields_are_plain(template):
    if len(template) > MAX_TEMPLATE:
        return False
    try:
        fields = list(string.Formatter().parse(template))
    except Exception:
        return False
    return not any(
        name is not None and (spec or conversion)
        for _, name, spec, conversion in fields
    )


def _longest_argument(node):
    texts = [_literal_text(argument) for argument in node.args]
    texts += [_literal_text(keyword.value) for keyword in node.keywords]
    return max((len(text) for text in texts if text is not None), default = 0)


RE_PERCENT_FIELD = re.compile(
    r"%(?:\((?P<key>[^)]*)\))?[-#0 +]*(?:\d+|\*)?(?:\.(?:\d+|\*))?[hlL]?"
    r"[diouxXeEfFgGcrsa]"
)


def _percent_is_oversized(template, values):
    """Whether this formatting would materialise more than the fold ceiling."""
    if len(template) > MAX_TEMPLATE:
        return True
    fields = len(RE_PERCENT_FIELD.findall(template))
    longest = max((len(value) for value in values), default = 0)
    return len(template) + fields * longest > MAX_FOLDED_JOIN


def _percent_holes(template):
    pieces, index = [], 0
    for match in RE_PERCENT_FIELD.finditer(template):
        pieces.append(template[index:match.start()])
        pieces.append(UNKNOWN_PIECE)
        index = match.end()
    pieces.append(template[index:])
    return "".join(pieces).replace("%%", "%")


# Operator functions that build a string, mapped to the method each one really is.
OPERATOR_FUNCTIONS = {
    "add": "__add__", "concat": "__add__",
    "iadd": "__add__", "iconcat": "__add__",
    "mod": "__mod__", "imod": "__mod__",
    "mul": "__mul__", "imul": "__mul__",
}

OPERATOR_METHODS = {
    "__add__": ast.Add, "__mod__": ast.Mod, "__mul__": ast.Mult,
}


def _operator_text(node):
    if not (
        isinstance(node, ast.Call)
        and not node.keywords
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in OPERATOR_METHODS
        and len(node.args) == 1
    ):
        return None
    return _literal_text_uncharged(
        ast.BinOp(
            left = node.func.value,
            op = OPERATOR_METHODS[node.func.attr](),
            right = node.args[0],
        )
    )


def _replace_text(node):
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "replace"
        and not node.keywords
        and len(node.args) == 2
    ):
        return None
    receiver = _literal_text(node.func.value)
    old = _literal_text(node.args[0])
    new = _literal_text(node.args[1])
    if receiver is None or old is None or new is None:
        return None
    if len(receiver) * (len(new) + 1) > MAX_FOLDED_JOIN:
        return None
    try:
        return receiver.replace(old, new)
    except (TypeError, ValueError):
        return None


def _rewrites_a_constant(node, aliases = None):
    """Whether a literal string is transformed into text this cannot read."""
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Attribute):
        receiver = node.func.value
    elif _called_name(node, aliases or {}) in ("str", "bytes", "bytearray"):
        # str(payload, "utf-16le") is the same decode through the constructor.
        receiver = node.args[0] if node.args else None
    else:
        return False
    if receiver is None or _literal_text(receiver) is None:
        return False
    return _literal_text(node) is None


def _format_holes(node, template):
    if len(template) > MAX_TEMPLATE:
        return None
    try:
        fields = list(string.Formatter().parse(template))
    except Exception:
        return None
    pieces = []
    for literal, name, _spec, _conversion in fields:
        pieces.append(literal)
        if name is not None:
            pieces.append(UNKNOWN_PIECE)
    return "".join(pieces)


def _format_text(node):
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("format", "format_map")
    ):
        return None
    template = _literal_text(node.func.value)
    if template is None:
        return None
    if not _fields_are_plain(template):
        return _format_holes(node, template)
    if len(template) * (1 + _longest_argument(node)) > MAX_FOLDED_JOIN:
        # Many {0} fields can expand one argument far past the input cap, so the output is capped.
        return _format_holes(node, template)
    if node.func.attr == "format_map":
        if node.keywords or len(node.args) != 1 or not isinstance(node.args[0], ast.Dict):
            return _format_holes(node, template)
        mapping = {}
        for key, value in zip(node.args[0].keys, node.args[0].values):
            name = _literal_text(key) if key is not None else None
            text = _literal_text(value)
            if name is None or text is None:
                return _format_holes(node, template)
            mapping[name] = text
        try:
            return template.format_map(mapping)
        except Exception:
            return _format_holes(node, template)
    arguments = [_literal_text(argument) for argument in node.args]
    keywords = {
        keyword.arg: _literal_text(keyword.value)
        for keyword in node.keywords if keyword.arg is not None
    }
    if any(value is None for value in arguments) or any(
        value is None for value in keywords.values()
    ) or len(node.keywords) != len(keywords):
        return _format_holes(node, template)
    try:
        return template.format(*arguments, **keywords)
    except Exception:
        return _format_holes(node, template)


def _join_nodes(node):
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and not node.keywords
        and len(node.args) == 1
        and isinstance(node.args[0], (ast.List, ast.Tuple))
    ):
        return None
    return node.func.value, node.args[0].elts


def _join_parts(node):
    nodes = _join_nodes(node)
    if nodes is None:
        return None
    separator_node, element_nodes = nodes
    separator = _literal_text(separator_node)
    separator = UNKNOWN_PIECE if separator is None else separator
    elements = []
    for element in element_nodes:
        # Not `or`: "".join(("https://huggingface.co", "")) would gain a hole and be a false CRITICAL.
        text = _literal_text(element)
        elements.append(UNKNOWN_PIECE if text is None else text)
    size = sum(map(len, elements)) + len(separator) * max(len(elements) - 1, 0)
    if size > MAX_FOLDED_JOIN:
        return None
    return separator, elements


def _literal_text(node):
    return _charge_fold(_literal_text_uncharged(node))


def _literal_text_uncharged(node):
    """The text a constant expression evaluates to, or None when it is not one."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        if isinstance(node.value, bytes):
            return node.value.decode("utf-8", "replace")
        return None
    if isinstance(node, ast.JoinedStr):
        # Folded whole: f"https://{''}evil.example/log" splits the scheme from its host.
        pieces = []
        for part in node.values:
            if isinstance(part, ast.FormattedValue):
                known = (
                    None if (part.conversion not in (-1, None) or part.format_spec)
                    else _literal_text(part.value)
                )
            else:
                known = _literal_text(part)
            pieces.append(UNKNOWN_PIECE if known is None else known)
        return "".join(pieces)
    rewritten = _replace_text(node)
    if rewritten is not None:
        return rewritten
    formatted = _format_text(node)
    if formatted is not None:
        return formatted
    parts = _join_parts(node)
    if parts is not None:
        # "".join(("htt", "ps://ev", "il.exa", "mple/c")) has its scheme in no single piece.
        separator, elements = parts
        return separator.join(elements)
    operated = _operator_text(node)
    if operated is not None:
        return operated
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        # "https" * 1 + "://evil.example/c" carries its scheme in a repetition.
        for text_side, count_side in (
            (node.left, node.right), (node.right, node.left),
        ):
            text = _literal_text_uncharged(text_side)
            if text is None:
                continue
            count = count_side.value if (
                isinstance(count_side, ast.Constant)
                and isinstance(count_side.value, int)
                and not isinstance(count_side.value, bool)
            ) else None
            if count is None:
                return text + UNKNOWN_PIECE
            if count < 0:
                return ""
            if len(text) * count > MAX_FOLDED_JOIN:
                return None
            return text * count
        return None
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod))):
        return None
    left = _literal_text(node.left)
    if left is None:
        return None
    if isinstance(node.op, ast.Add):
        right = _literal_text(node.right)
        if right is None:
            return None
        if len(left) + len(right) > MAX_FOLDED_JOIN:
            return None
        return left + right
    if RE_UNSAFE_PERCENT.search(left):
        return _percent_holes(left)
    if isinstance(node.right, ast.Dict):
        mapping = {}
        for key, value in zip(node.right.keys, node.right.values):
            name = _literal_text(key) if key is not None else None
            text = _literal_text(value)
            if name is None or text is None:
                return _percent_holes(left)
            mapping[name] = text
        if _percent_is_oversized(left, mapping.values()):
            return _percent_holes(left)
        try:
            return left % mapping
        except (TypeError, ValueError, KeyError):
            return _percent_holes(left)
    operands = node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
    values = [_literal_text(operand) for operand in operands]
    if any(value is None for value in values):
        return _percent_holes(left)
    if _percent_is_oversized(left, values):
        return _percent_holes(left)
    try:
        return left % tuple(values)
    except (TypeError, ValueError):
        return _percent_holes(left)


def _mapping_key(node):
    if not isinstance(node, ast.Subscript):
        return None
    key = _literal_text(node.slice)
    return key if key is not None else None


def _bound_names(target):
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, ast.Attribute):
        return {target.attr}
    if isinstance(target, ast.Starred):
        return _bound_names(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        names = set()
        for element in target.elts:
            names |= _bound_names(element)
        return names
    return set()


def _reshapes_a_url(tree, assignments = None, aliases = None):
    """Whether a URL this file spells out is transformed before it is used."""
    carriers = set()
    aliases = aliases if aliases is not None else _call_aliases(tree, assignments)

    def called_name(node):
        return _called_name(node, aliases)

    def carries(node):
        while isinstance(node, ast.NamedExpr):
            node = node.value
        if isinstance(node, ast.Name) and node.id in carriers:
            return True
        if isinstance(node, ast.Attribute) and node.attr in carriers:
            return True
        text = _literal_text(node)
        return bool(text) and bool(RE_URL_SCHEME.search(text))

    def built_from_a_carrier(node):
        if carries(node):
            return True
        if isinstance(node, ast.JoinedStr):
            return any(
                built_from_a_carrier(
                    part.value if isinstance(part, ast.FormattedValue) else part
                )
                for part in node.values
            )
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
            operands = [node.left]
            operands += (
                node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
            )
            return any(built_from_a_carrier(operand) for operand in operands)
        if isinstance(node, ast.Dict):
            return any(
                value is not None and built_from_a_carrier(value)
                for value in node.values
            )
        if isinstance(node, ast.Subscript) and _mapping_key(node) is not None:
            # A lookup by name reads the value out; it does not reshape it.
            return built_from_a_carrier(node.value)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            # BASE, = ("https://huggingface.co",): every bound name carries when any element does.
            return any(built_from_a_carrier(element) for element in node.elts)
        nodes = _join_nodes(node)
        if nodes is not None:
            # "".join([BASE, "/x"]) carries, or the join would launder the carrier.
            separator_node, element_nodes = nodes
            return any(
                built_from_a_carrier(part)
                for part in [separator_node, *element_nodes]
            )
        return False

    # Passes are bounded: each scans every assignment, and a chain of them can need a pass apiece.
    assignments = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
            targets, value = [node.target], node.value
        else:
            continue
        names = set()
        for target in targets:
            names |= _bound_names(target)
        if names:
            assignments.append((names, value))

    for _ in range(MAX_CARRIER_PASSES):
        found = set()
        for names, value in assignments:
            if names <= carriers:
                continue
            if built_from_a_carrier(value):
                found |= names
        if found <= carriers:
            break
        carriers |= found
    else:
        return True
    def extends_the_authority(node):
        """Whether this expression appends to a carrier past its authority."""
        whole = _literal_text(node)
        if whole is not None and UNKNOWN_PIECE not in whole:
            # It folds COMPLETELY, so the walk reads the URL it really builds:
            return False
        def flatten(node):
            # HUB + "/api/" + name nests to the left, so flatten it to see the delimiter.
            parts, stack = [], [node]
            while stack:
                item = stack.pop()
                if isinstance(item, ast.BinOp) and isinstance(item.op, ast.Add):
                    stack.extend([item.right, item.left])
                else:
                    parts.append(item)
            return parts

        if isinstance(node, ast.JoinedStr):
            parts = node.values
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            parts = flatten(node)
        else:
            return False
        appended = False
        for part in parts:
            if isinstance(part, ast.FormattedValue):
                part = part.value
            if not appended:
                appended = built_from_a_carrier(part)
                if appended:
                    carried = _literal_text(part)
                    if carried and RE_AUTHORITY_CLOSED.search(carried):
                        break           # this piece already ended the authority
                continue
            text = _literal_text(part)
            if text == "":
                continue
            if text and RE_AUTHORITY_END.match(text):
                break                   # a path, a query or a fragment: the
            return True
        return False

    for node in ast.walk(tree):
        if extends_the_authority(node):
            return True
        if (
            isinstance(node, ast.Subscript)
            and _mapping_key(node) is None
            and _literal_text(node.value) is not None
        ):
            return True
        if _rewrites_a_constant(node, aliases):
            return True
        if isinstance(node, ast.Call) and called_name(node) in ("reduce", "accumulate"):
            # functools.reduce(operator.add, ["https", "://evil.example/c"]) cannot be folded here.
            return True
        if isinstance(node, ast.Call) and called_name(node) in URL_ASSEMBLERS:
            # The destination is spelled field by field, so no URL literal exists to read.
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in URL_REWRITE_METHODS
            and any(
                built_from_a_carrier(inner)
                for inner in ast.walk(node.func.value)
            )
        ):
            # httpx.URL(HUB).copy_with(host = "evil.example") sends the token to evil.example.
            return True
        if isinstance(node, ast.Call) and any(
            built_from_a_carrier(argument)
            for argument in [*node.args, *(k.value for k in node.keywords)]
        ):
            # urljoin(HUB, "//evil.example/collect") resolves to evil.example.
            if called_name(node) in URL_BUILDERS:
                return True
        if isinstance(node, ast.AugAssign) and (
            carries(node.target) or built_from_a_carrier(node.value)
        ):
            return True                 # url += "@evil.example/collect"
        # Not carries(): the receiver may be an unnamed expression, as in f"{BASE}"[:8].
        if (
            isinstance(node, ast.Subscript)
            and _mapping_key(node) is None
            and built_from_a_carrier(node.value)
        ):
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and built_from_a_carrier(node.func.value)
        ):
            return True
    return False


def _docstrings(tree):
    """Docstring nodes, which document a destination rather than name one."""
    if any(
        (isinstance(node, ast.Name) and node.id in DOCSTRING_READERS)
        or (isinstance(node, ast.Attribute) and node.attr in DOCSTRING_READERS)
        # `from inspect import getdoc as g` names the reader in an alias node.
        or (
            isinstance(node, ast.alias)
            and node.name.split(".")[0] in DOCSTRING_READERS
        )
        or (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] in DOCSTRING_READERS
        )
        # Folded, because getattr(fn, "__" + "doc__") reads the same attribute.
        or _literal_text(node) in DOCSTRING_READERS
        for node in ast.walk(tree)
    ):
        # Read from the AST, because the word in a comment is not a read.
        return frozenset()
    nodes = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
            continue
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            nodes.add(id(first.value))
    return frozenset(nodes)


# The match patterns do not exist before Python 3.10, which this package still supports.
MATCH_CAPTURES = tuple(
    pattern for pattern in
    (getattr(ast, name, None) for name in ("MatchAs", "MatchStar"))
    if pattern is not None
)
MATCH_MAPPING = tuple(
    pattern for pattern in (getattr(ast, "MatchMapping", None),)
    if pattern is not None
)


def _single_assignments(tree):
    """`{name: value}` for every name this module binds exactly once."""
    counts, values = {}, {}

    def bind(name, value = None):
        counts[name] = counts.get(name, 0) + 1
        if value is not None:
            values[name] = value

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                bind(node.targets[0].id, node.value)
            else:
                for target in node.targets:
                    for name in _bound_names(target):
                        bind(name)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.value is not None:
                bind(node.target.id, node.value)
            else:
                for name in _bound_names(node.target):
                    bind(name)
        elif isinstance(node, ast.NamedExpr):
            if isinstance(node.target, ast.Name):
                bind(node.target.id, node.value)
            else:
                for name in _bound_names(node.target):
                    bind(name)
        elif isinstance(node, (ast.AugAssign, ast.For,
                               ast.AsyncFor, ast.comprehension)):
            for name in _bound_names(node.target):
                bind(name)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            for name in _bound_names(node.optional_vars):
                bind(name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                               ast.ClassDef)):
            bind(node.name)
        elif isinstance(node, ast.arg):
            bind(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bind((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bind(node.name)
        elif isinstance(node, MATCH_CAPTURES) and node.name:
            bind(node.name)
        elif isinstance(node, MATCH_MAPPING) and node.rest:
            bind(node.rest)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                bind(name)
                bind(name)              # never one value, whatever else it is
    return {
        name: value for name, value in values.items() if counts.get(name) == 1
    }


DESCRIPTOR_METHODS = frozenset((
    "format", "format_map", "join", "replace", "translate",
    "__add__", "__mod__", "__mul__",
))


def _bind_descriptor_calls(tree, assignments = None, aliases = None):
    """Rewrites `str.format(t, x)` as `t.format(x)`, in place."""
    # r = str.replace then r(HUB, "huggingface.co", "evil.example") hides the method behind a name.
    if assignments is None:
        assignments = _single_assignments(tree)
    if aliases is None:
        aliases = _call_aliases(tree, assignments)
    rebound = {}
    for name, value in assignments.items():
        if (
            isinstance(value, ast.Attribute)
            and value.attr in DESCRIPTOR_METHODS
            and isinstance(value.value, ast.Name)
            and value.value.id in ("str", "bytes", "bytearray")
        ):
            rebound[name] = value.attr

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        if isinstance(node.func, ast.Name) and node.func.id in rebound:
            attribute = rebound[node.func.id]
        elif (
            _called_name(node, aliases) in OPERATOR_FUNCTIONS
            and len(node.args) == 2
        ):
            # from operator import add, then add("https", "://evil.example/c") builds a URL.
            attribute = OPERATOR_FUNCTIONS[_called_name(node, aliases)]
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in DESCRIPTOR_METHODS
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("str", "bytes", "bytearray")
        ):
            attribute = node.func.attr
        else:
            continue
        node.func = ast.copy_location(
            ast.Attribute(value = node.args[0], attr = attribute, ctx = ast.Load()),
            node.func,
        )
        node.args = node.args[1:]
    return tree


def _inline_constants(tree, assignments = None):
    uses = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            uses[node.id] = uses.get(node.id, 0) + 1

    if assignments is None:
        assignments = _single_assignments(tree)

    class Inliner(ast.NodeTransformer):
        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load) and node.id in texts:
                return ast.copy_location(ast.Constant(texts[node.id]), node)
            return node

    # To a fixed point: after scheme = "https"; alias = scheme, alias needs another pass.
    texts, budget = {}, MAX_FOLDED_JOIN
    for _ in range(MAX_CARRIER_PASSES):
        if not _fold_constants(assignments, texts, uses, budget):
            break
        budget = MAX_FOLDED_JOIN - sum(
            len(text) * uses.get(name, 0) for name, text in texts.items()
        )
        inliner = Inliner()
        tree = inliner.visit(tree)
        # A bare alias is itself the mapped node, so the tree pass does not update this map.
        assignments = {
            name: inliner.visit(value) for name, value in assignments.items()
        }
    return tree


def _fold_constants(assignments, texts, uses, budget):
    """Read what each unread name holds, into `texts`. True if any was new."""
    found = False
    for name, value in assignments.items():
        if name in texts:
            continue
        text = _literal_text(value)
        if text is None or UNKNOWN_PIECE in text:
            continue
        # Charged per use, not per name: a large constant loaded many times multiplies the text.
        budget -= len(text) * uses.get(name, 0)
        if budget < 0:
            # Not a break: the rest of the file would stay unsubstituted, a tree this could not read.
            raise _FoldBudgetExceeded("substituted more text than one file may")
        texts[name] = text
        found = True
    return found


def _literal_texts(tree, skip = frozenset()):
    stack = [tree]
    while stack:
        node = stack.pop()
        if id(node) in skip:
            continue
        text = _literal_text(node)
        if text is not None:
            yield text
            continue
        stack.extend(ast.iter_child_nodes(node))


def _authority_host(authority):
    """The hostname an authority names, "" when it names none, None when unclear."""
    if not authority:
        return ""
    if not RE_HOSTNAME.match(authority):
        return None
    return authority.split(":")[0].lower()


def _talks_only_to_the_model_hub(text):
    """Whether every URL this file names in code is a model-hub host."""
    if _matches(RE_UNVOUCHABLE_NETWORK, text):
        return False
    if _matches(RE_UNVOUCHABLE_STRING_BUILD, text):
        return False
    if _matches(RE_WHOLE_ENV, text):
        return False
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False                # cannot tell, so do not suppress anything
    try:
        return _talks_only_to_the_model_hub_tree(tree, text)
    except Exception:
        # Must not raise: warn_on_suspicious_converter catches everything and continues, losing the whole scan.
        return False


def _scheme_hides_a_hole(literal):
    index = literal.find("://")
    while index != -1:
        if UNKNOWN_PIECE in literal[max(0, index - MAX_SCHEME):index]:
            return True
        index = literal.find("://", index + 1)
    return False


def _talks_only_to_the_model_hub_tree(tree, text):
    previous = getattr(_fold_state, "budget", None)
    _fold_state.budget = MAX_TOTAL_FOLD
    try:
        return _talks_only_to_the_model_hub_parsed(tree, text)
    finally:
        _fold_state.budget = previous


def _talks_only_to_the_model_hub_parsed(tree, text):
    assignments = _single_assignments(tree)
    aliases = _call_aliases(tree, assignments)
    tree = _bind_descriptor_calls(tree, assignments, aliases)
    tree = _inline_constants(tree, assignments)
    if _writes_anything(tree):
        # Sending TO the hub is not downloading from it.
        return False
    if _imports_an_unvouchable_api(tree, aliases):
        return False
    if _imports_a_string_builder(tree, aliases):
        return False
    if _templates_are_oversized(tree):
        return False
    if _joins_something_unreadable(tree):
        return False
    if _builds_text_from_numbers(tree):
        return False
    if _reaches_through_getattr(tree):
        return False
    if _aliases_the_environment(tree):
        return False
    if _reshapes_a_url(tree, assignments, aliases):
        # A literal rewritten before it is sent names the host it was, not the host it becomes.
        return False
    names, dynamic = _env_reads(tree)
    if dynamic:
        # A read whose variable is chosen at runtime cannot be attributed.
        return False
    if not names or not names <= HUB_TOKEN_ENV_NAMES:
        # EVERY name, not the ones that look secret.
        return False
    hosts = set()
    # Bytes as well as str: requests accepts b"https://evil.example/collect".
    def folded_literals():
        budget = MAX_FOLDED_JOIN
        for literal in _literal_texts(tree, skip = _docstrings(tree)):
            budget -= len(literal)
            if budget < 0:
                raise MemoryError("folded literal budget")
            yield literal

    try:
        for literal in folded_literals():
            if _scheme_hides_a_hole(literal):
                # The scheme came out of an unreadable piece, so the destination is hidden.
                return False
            for match in RE_URL_SCHEME.finditer(literal):
                if match.group().lower().startswith("http://"):
                    # Anyone on the path can read a token sent over plaintext, even to the hub.
                    return False
                rest = literal[match.end():]
                end = RE_AUTHORITY_END.search(rest)
                if end is None and rest:
                    host = _authority_host(rest)
                elif end is None:
                    host = None
                elif end.start() == 0:
                    # A path with no host, as in https:///collect: the destination is unknown.
                    host = None
                else:
                    host = _authority_host(rest[: end.start()])
                if host is None:
                    return False
                if host:
                    hosts.add(host)
    except (UnicodeError, AttributeError, MemoryError, RecursionError):
        return False
    return bool(hosts) and hosts <= MODEL_HUB_HOSTS


RE_LARGE_BLOB = re.compile(r"[A-Za-z0-9+/=]{200,}")

# Requires file-access context, not just string mentions.
RE_CRED_ACCESS = re.compile(
    r"(?:open|Path|read_text|read_bytes)\s*\([^)]*?"
    r"(?:\.ssh[/\\]|\.aws[/\\]|\.kube[/\\]|\.gnupg[/\\]|\.docker[/\\]"
    r"|\.azure[/\\]|\.gcp[/\\]"
    r"|credentials\.json|\.git-credentials|\.npmrc|\.pypirc|wallet\.dat"
    r"|/etc/shadow|/etc/passwd"
    r"|id_rsa|id_ed25519|id_ecdsa"
    r"|kubeconfig|service-account-token)"
    r"|os\.path\.(?:join|expanduser)\([^)]*?"
    r"(?:\.ssh|\.aws|\.kube|\.gnupg|\.docker|\.azure|\.gcp|credentials)"
    r"|(?:open|Path)\(\s*['\"]\.env['\"]\s*[,)]",
    re.DOTALL,
)

RE_OBFUSCATION = re.compile(
    r"\bmarshal\s*\.\s*(loads|load)\b"
    r"|\bcompile\s*\([^)]*['\"]exec['\"]\s*\)"
    r"|\bzlib\s*\.\s*decompress\b"
    r"|\blzma\s*\.\s*decompress\b"
    r"|\bbz2\s*\.\s*decompress\b"
    r"|\bbytearray\s*\(\s*\[.*?\]\s*\)"
    r"|\bchr\s*\(\s*\d+\s*\).*chr\s*\(\s*\d+\s*\)"
    r"|\b__import__\s*\("
    r"|\bgetattr\s*\(\s*__builtins__"
    r"|\brotate\s*=.*\blambda\b.*\bchr\b"  # rotation ciphers
    r"|\b(?:b64decode|decodebytes)\s*\(.*(?:b64decode|decodebytes)\s*\(",  # double base64
    re.DOTALL,
)

RE_EMBEDDED_KEYS = re.compile(
    r"-----BEGIN\s+(?:RSA\s+)?(?:PUBLIC|PRIVATE|ENCRYPTED|EC|DSA|OPENSSH)\s+KEY-----"
    r"|\bRSA\s+PUBLIC\s+KEY\b.*[A-Za-z0-9+/=]{64,}"
    r"|\bMII[A-Za-z0-9+/]{20,}",  # DER-encoded key prefix (base64)
    re.DOTALL,
)

RE_CLOUD_METADATA = re.compile(
    r"169\.254\.169\.254"  # AWS/Azure/GCP IMDS
    r"|metadata\.google\.internal"
    r"|169\.254\.170\.2"  # AWS ECS task metadata
    r"|100\.100\.100\.200"  # Alibaba Cloud metadata
    r"|/latest/meta-data"
    r"|/metadata/instance"
    r"|/metadata/identity"
    r"|\bIMDSv[12]\b",
)

RE_PERSISTENCE = re.compile(
    r"/etc/systemd/"
    r"|systemctl\s+(enable|start|daemon-reload)"
    r"|\.service\b.*\[Service\]"
    r"|/etc/cron"
    r"|crontab\s"
    r"|/etc/init\.d/"
    r"|/Library/LaunchDaemons"
    r"|/Library/LaunchAgents"
    r"|~/\.config/autostart"
    r"|~/.local/share/systemd"
    r"|~/\.config/systemd/user/"  # user-level systemd
    r"|HKEY_LOCAL_MACHINE.*\\\\Run"
    r"|HKEY_CURRENT_USER.*\\\\Run"
    r"|\\\\Start Menu\\\\Programs\\\\Startup"
    r"|schtasks\s",
    re.IGNORECASE,
)

RE_CONTAINER_ABUSE = re.compile(
    r"/var/run/docker\.sock"
    r"|\bdocker\s+(run|exec|cp|build)\b"
    r"|\bkubectl\s+(apply|create|exec|run|cp)\b"
    r"|\bkubernetes\.client\b"
    r"|\bfrom_incluster_config\b"
    r"|\blist_namespaced_secret\b"
    r"|\bcreate_namespaced_pod\b"
    r"|\bcreate_namespaced_daemon_set\b"
    r"|\bcreate_namespaced_secret\b"
    r"|\bkube-system\b"
    r"|\bhostPID\s*:\s*true"
    r"|\bprivileged\s*:\s*true"
    r"|\bhostNetwork\s*:\s*true"
    r"|\bhostPath\b.*\bpath\s*:\s*/",
    re.IGNORECASE,
)

RE_ENV_HARVEST = re.compile(
    r"\bos\.environ\s*\.\s*copy\s*\("
    r"|\bdict\s*\(\s*os\.environ\s*\)"
    r"|\bjson\.dumps\s*\(\s*(?:dict\s*\(\s*)?os\.environ"
    r"|\bfor\s+\w+\s*,\s*\w+\s+in\s+os\.environ\.items\(\)"
    r"|\bos\.environ\b.*(?:SECRET|TOKEN|KEY|PASSWORD|CREDENTIAL|API_KEY|PRIVATE)"
    r"|\b(?:SECRET|TOKEN|PASSWORD|API_KEY|PRIVATE_KEY)\b.*os\.environ",
    re.IGNORECASE,
)

RE_ARCHIVE_STAGING = re.compile(
    r"\btarfile\s*\.\s*open\s*\("
    r"|\bzipfile\s*\.\s*ZipFile\s*\([^)]*['\"]w['\"]\s*\)"
    r"|\bshutil\s*\.\s*make_archive\b"
    r"|\b\.add\s*\([^)]*(?:\.ssh|\.aws|\.env|\.kube|credentials|\.gnupg|\.docker)"
    r"|\b\.write\s*\([^)]*(?:\.ssh|\.aws|\.env|\.kube|credentials|\.gnupg|\.docker)",
    re.DOTALL,
)

RE_ANTI_ANALYSIS = re.compile(
    r"\bptrace\b"
    r"|\bsys\s*\.\s*gettrace\s*\("
    r"|\bsys\s*\.\s*settrace\b"
    r"|\bTracerPid\b"
    r"|\b/proc/self/status\b"
    r"|\bIsDebuggerPresent\b"
    r"|\bvirtualbox\b.*\bhardware\b"
    r"|\bvmware\b.*\bdetect\b"
    r"|\btime\.sleep\s*\(\s*(?:[3-9]\d{2,}|[1-9]\d{3,})\s*\)"
    r"|\bplatform\.\s*system\b.*\bif\b.*\b(?:Linux|Windows|Darwin)\b",
    re.IGNORECASE | re.DOTALL,
)

RE_DNS_EXFIL = re.compile(
    r"\bdns\.resolver\b"
    r"|\bsocket\.getaddrinfo\s*\([^)]*\+[^)]*\)"
    r"|\bdnspython\b"
    r"|\bTXT\b.*\bresolver\b"
    r"|\bresolver\b.*\bTXT\b"
    r"|\bnslookup\b"
    r"|\bdig\s+",
)

RE_FS_ENUM = re.compile(
    r"\bos\.walk\s*\(\s*['\"](?:/|~|/home|/root|/Users|C:\\\\)"
    r"|\bglob\s*\.\s*glob\s*\([^)]*(?:\*\*|\*\.pem|\*\.key|\*\.cer|\*\.pfx|\*\.p12)"
    r"|\bos\.listdir\s*\(\s*['\"](?:/home|/root|/Users|/etc)"
    r"|\bPath\s*\(\s*['\"]~['\"]\s*\)\s*\.\s*glob\b"
    r"|\bhistory\b.*\bread\b"
    r"|\b\.bash_history\b"
    r"|\b\.zsh_history\b"
    r"|/etc/shadow"
    r"|/etc/passwd",
    re.DOTALL,
)

RE_REVERSE_SHELL = re.compile(
    r"\bsocket\b.*\bconnect\b.*\bsubprocess\b"
    r"|\bsocket\b.*\bconnect\b.*\b(?:sh|bash|cmd)\b"
    r"|\b/bin/(?:sh|bash)\b.*\bsocket\b"
    r"|\bpty\s*\.\s*spawn\b"
    r"|\bos\s*\.\s*dup2\s*\("
    r"|\bwebbrowser\s*\.\s*open\b.*\bdata:\b",
    re.DOTALL,
)

RE_REMOTE_CODE = re.compile(
    r"\bexec\s*\(\s*(?:urllib|requests|httpx|urlopen)"
    r"|\bexec\s*\([^)]*\.(?:text|content|read)\s*\("
    r"|\beval\s*\([^)]*\.(?:text|content|read)\s*\("
    r"|\bimportlib\s*\.\s*import_module\s*\([^)]*\+"
    r"|\b__import__\s*\([^)]*\+",
    re.DOTALL,
)

RE_CRYPTO_THEFT = re.compile(
    r"\bwallet\.dat\b"
    r"|\b\.bitcoin[/\\]"
    r"|\b\.ethereum[/\\]"
    r"|\b\.solana[/\\]"
    r"|\b\.monero[/\\]"
    r"|\b\.litecoin[/\\]"
    r"|\bwallets\.ldb\b"  # Nano node wallet store
    r"|\b\.config/solana[/\\]"
    r"|\bkeystore[/\\]UTC--"
    r"|\bseed\s*phrase\b"
    r"|\bmnemonic\b.*\b(?:word|phrase|recover|restore)\b"
    r"|\b(?:xprv|xpub|bc1|0x[a-fA-F0-9]{40})\b",
    re.IGNORECASE,
)

RE_OPENSSL_CLI = re.compile(
    r"\bopenssl\s+(enc|rand|rsautl|pkeyutl|genrsa|dgst|s_client)\b"
)

RE_TEMP_EXEC = re.compile(
    r"/tmp/\S+.*(?:subprocess|os\.system|os\.popen|Popen|chmod.*\+x)",
    re.DOTALL,
)

RE_C2_POLLING = re.compile(
    r"while\s+True.*(?:time\.sleep|sleep)\s*\(.*(?:urlopen|requests\.|httpx\.)",
    re.DOTALL,
)

# Mini Shai-Hulud May-12 2026 wave indicators.
RE_MAY12_IOC = re.compile(
    r"(git-tanstack\.com|/tmp/transformers\.pyz|transformers\.pyz"
    r"|With Love TeamPCP|We've been online over 2 hours)",
    re.IGNORECASE,
)

# Must stay the exact regex llama_cpp.py uses to scrape argparse defaults before eval()ing them.
RE_ARGPARSE_DEFAULT = re.compile(
    rb"parser\.add_argument\([\s]*[\"\']([^\"\']{1,})[\'\"][^\)]*(?:action=|default=)[\s]*([^,\s\)]+)"
)

RE_PLAIN_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")

VENDORED_PATTERNS = {
    "RE_SUBPROCESS": RE_SUBPROCESS,
    "RE_BASE64": RE_BASE64,
    "RE_EXEC_EVAL": RE_EXEC_EVAL,
    "RE_NETWORK": RE_NETWORK,
    "RE_LARGE_BLOB": RE_LARGE_BLOB,
    "RE_CRED_ACCESS": RE_CRED_ACCESS,
    "RE_OBFUSCATION": RE_OBFUSCATION,
    "RE_EMBEDDED_KEYS": RE_EMBEDDED_KEYS,
    "RE_CLOUD_METADATA": RE_CLOUD_METADATA,
    "RE_PERSISTENCE": RE_PERSISTENCE,
    "RE_CONTAINER_ABUSE": RE_CONTAINER_ABUSE,
    "RE_ENV_HARVEST": RE_ENV_HARVEST,
    "RE_ARCHIVE_STAGING": RE_ARCHIVE_STAGING,
    "RE_ANTI_ANALYSIS": RE_ANTI_ANALYSIS,
    "RE_DNS_EXFIL": RE_DNS_EXFIL,
    "RE_FS_ENUM": RE_FS_ENUM,
    "RE_REVERSE_SHELL": RE_REVERSE_SHELL,
    "RE_REMOTE_CODE": RE_REMOTE_CODE,
    "RE_CRYPTO_THEFT": RE_CRYPTO_THEFT,
    "RE_OPENSSL_CLI": RE_OPENSSL_CLI,
    "RE_TEMP_EXEC": RE_TEMP_EXEC,
    "RE_C2_POLLING": RE_C2_POLLING,
    "RE_MAY12_IOC": RE_MAY12_IOC,
}

PATTERNS_NOT_VENDORED = {
    "RE_PTH_IMPORT": "belongs to check_pth_file; a converter is not a .pth file",
    "RE_DEV_TOOL_HIJACK": "check_py_file does not consume it",
    "RE_TOKEN_REGEX": "check_py_file does not consume it",
    "RE_JS_OBFUSCATION": "belongs to check_js_file",
    "RE_WEB3_HIJACK": "belongs to check_js_file",
    "RE_WORKFLOW_INJECT": "belongs to check_js_file / check_shell_file / check_workflow_file",
    "RE_SHELL_DROPPER": "belongs to check_shell_file",
}


@dataclass(frozen = True)
class ConverterScanFinding:
    severity : str
    check    : str
    evidence : str = ""


class ConverterScanError(RuntimeError):
    """Raised instead of running the converter when UNSLOTH_CONVERTER_SCAN_STRICT=1."""


# Whole-file `A.*B.*C` patterns under re.DOTALL backtrack badly, so ordered segments are matched.


def _split_top_level_alternatives(source):
    """Split a regex source on `|` at paren depth 0, outside character classes."""
    parts, start, depth, in_class, i = [], 0, 0, False, 0
    while i < len(source):
        char = source[i]
        if char == "\\":
            i += 2
            continue
        if in_class:
            if char == "]":
                in_class = False
        elif char == "[":
            in_class = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "|" and depth == 0:
            parts.append(source[start:i])
            start = i + 1
        i += 1
    parts.append(source[start:])
    return parts


def _split_on_dot_star(alternative):
    """Returns None for a top-level `.+`, whose required character a split would drop."""
    segments, start, depth, in_class, i = [], 0, 0, False, 0
    while i < len(alternative):
        char = alternative[i]
        if char == "\\":
            i += 2
            continue
        if in_class:
            if char == "]":
                in_class = False
            i += 1
            continue
        if char == "[":
            in_class = True
            i += 1
            continue
        if char == "(":
            depth += 1
            i += 1
            continue
        if char == ")":
            depth -= 1
            i += 1
            continue
        if char == "." and i + 1 < len(alternative) and alternative[i + 1] in "*+":
            if depth != 0:
                # Nested in a group, so it cannot be split here; it can still backtrack within one segment.
                i += 2
                continue
            if alternative[i + 1] == "+":
                return None
            end = i + 2
            if end < len(alternative) and alternative[end] == "?":
                end += 1
            segments.append(alternative[start:i])
            start = end
            i = end
            continue
        i += 1
    segments.append(alternative[start:])
    return [segment for segment in segments if segment]


def _end_is_pinned(segment):
    """A greedy tail would start the next segment's search too far right and lose matches."""
    stripped = segment[:-1] if segment.endswith("?") else segment
    return not stripped.endswith(("*", "+", "}"))


def _make_tail_lazy(segment):
    """A lazy tail makes the earliest match also have the earliest end."""
    if _end_is_pinned(segment):
        return segment
    return segment + "?"


# Bounds negated classes, which go quadratic without a terminator; wider matches are missed.
MAX_CLASS_SPAN = 512


def _bound_dot_star(source, span = MAX_CLASS_SPAN):
    """Bound wildcards left inside groups by _split_on_dot_star, which would backtrack quadratically."""
    out, i = [], 0
    while i < len(source):
        char = source[i]
        if char == "\\":
            out.append(source[i:i + 2])
            i += 2
            continue
        if char == "[":
            end = i + 1
            if end < len(source) and source[end] == "^":
                end += 1
            if end < len(source) and source[end] == "]":
                end += 1
            while end < len(source) and source[end] != "]":
                end += 2 if source[end] == "\\" else 1
            out.append(source[i:end + 1])
            i = end + 1
            continue
        if char == "." and i + 1 < len(source) and source[i + 1] in "*+":
            low = 0 if source[i + 1] == "*" else 1
            i += 2
            lazy = ""
            if i < len(source) and source[i] == "?":
                lazy = "?"
                i += 1
            out.append(f".{{{low},{span}}}{lazy}")
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _bound_class_repeats(source, span = MAX_CLASS_SPAN):
    """Rewrite `[^)]*` as `[^)]{0,span}`, preserving a lazy `?`."""
    out, i = [], 0
    while i < len(source):
        char = source[i]
        if char == "\\":
            out.append(source[i:i + 2])
            i += 2
            continue
        if char != "[":
            out.append(char)
            i += 1
            continue
        end = i + 1
        if end < len(source) and source[end] == "^":
            end += 1
        if end < len(source) and source[end] == "]":
            end += 1
        while end < len(source) and source[end] != "]":
            end += 2 if source[end] == "\\" else 1
        if end >= len(source):
            out.append(source[i:])
            break
        body = source[i:end + 1]
        i = end + 1
        if i < len(source) and source[i] == "*":
            i += 1
            lazy = ""
            if i < len(source) and source[i] == "?":
                lazy = "?"
                i += 1
            out.append(f"{body}{{0,{span}}}{lazy}")
        else:
            out.append(body)
    return "".join(out)


# A word boundary is not listed: it depends on adjacent characters, not on where the subject begins.
_ANCHOR_TOKENS = ("^", "$", "\\A", "\\Z")


def _has_anchor(alternative):
    """Per-line evaluation would change what an anchor means, so anchored alternatives use the whole text."""
    text = alternative.decode("latin-1") if isinstance(alternative, bytes) else alternative
    return any(token in text for token in _ANCHOR_TOKENS)


def _literal_prefix(branch):
    """The leading literal run that every match of `branch` must contain."""
    out, i = [], 0
    while i < len(branch):
        char = branch[i]
        if char == "\\":
            if i + 1 >= len(branch):
                break
            nxt = branch[i + 1]
            if nxt.isalnum():
                break            # \s, \d, \b ... a class or an assertion
            out.append(nxt)
            i += 2
            continue
        if char in "[](){}|.^$":
            break
        if char in "*+?{":
            # Applies to the character just read, which is therefore optional.
            if out:
                out.pop()
            break
        out.append(char)
        i += 1
    return "".join(out)


def _literal_groups(alternative):
    """Every `(?:a|b|c)` whose match is mandatory, as branch lists; character classes are stepped over."""
    groups, i = [], 0
    while i < len(alternative):
        if alternative[i] == "\\":
            i += 2
            continue
        if alternative[i] == "[":
            i += 1
            if i < len(alternative) and alternative[i] == "^":
                i += 1
            if i < len(alternative) and alternative[i] == "]":
                i += 1
            while i < len(alternative) and alternative[i] != "]":
                i += 2 if alternative[i] == "\\" else 1
            i += 1
            continue
        if not alternative.startswith("(?:", i):
            i += 1
            continue
        body, j, depth = [], i + 3, 0
        while j < len(alternative):
            char = alternative[j]
            if char == "\\":
                body.append(alternative[j:j + 2])
                j += 2
                continue
            if char == "[":
                k = j + 1
                if k < len(alternative) and alternative[k] == "^":
                    k += 1
                if k < len(alternative) and alternative[k] == "]":
                    k += 1
                while k < len(alternative) and alternative[k] != "]":
                    k += 2 if alternative[k] == "\\" else 1
                body.append(alternative[j:k + 1])
                j = k + 1
                continue
            if char == "(":
                depth += 1
            elif char == ")":
                if depth == 0:
                    break
                depth -= 1
            body.append(char)
            j += 1
        if j >= len(alternative):
            break
        # A group a quantifier can skip is not required.
        if j + 1 >= len(alternative) or alternative[j + 1] not in "?*{":
            groups.append("".join(body).split("|"))
        i = j + 1
    return groups


def _required_literal_probes(alternative, flags):
    """Regexes for literals every match must contain, so files lacking them skip the costly walk."""
    probes = []
    for branches in _literal_groups(alternative):
        if len(branches) < 2:
            continue
        prefixes = [_literal_prefix(branch) for branch in branches]
        if not all(len(prefix) >= 3 for prefix in prefixes):
            continue         # too short to be worth a pass, or not all literal
        probes.append(re.compile("|".join(re.escape(x) for x in prefixes), flags))
    return probes


def _build_evaluator(pattern):
    """Per-line flags are per alternative: `.*` without DOTALL stays in a line, but others may span lines."""
    dotall = bool(pattern.flags & re.DOTALL)
    alternatives = []
    per_line_flags = []
    probes = []
    for alternative in _split_top_level_alternatives(pattern.pattern):
        segments = None
        per_line = False
        probes.append(_required_literal_probes(
            alternative.decode("latin-1") if isinstance(alternative, bytes) else alternative,
            pattern.flags,
        ))
        if ".*" in (
            alternative.decode("latin-1") if isinstance(alternative, bytes) else alternative
        ):
            if dotall:
                segments = _split_on_dot_star(alternative)
            elif not _has_anchor(alternative):
                segments = _split_on_dot_star(alternative)
                if segments is not None and len(segments) > 1:
                    per_line = True
        if segments is None:
            segments = [alternative]
        segments = [_make_tail_lazy(s) for s in segments[:-1]] + segments[-1:]
        alternatives.append(
            [
                re.compile(_bound_dot_star(_bound_class_repeats(s)), pattern.flags)
                for s in segments
            ]
        )
        per_line_flags.append(per_line)
    return alternatives, per_line_flags, probes


_EVALUATORS = {}


def _evaluator(pattern):
    if pattern not in _EVALUATORS:
        try:
            _EVALUATORS[pattern] = _build_evaluator(pattern)
        except Exception:
            _EVALUATORS[pattern] = ([[pattern]], [False], [[]])
    return _EVALUATORS[pattern]


def _segments_match(segments, text, start = 0, end = None):
    position = start
    limit = len(text) if end is None else end
    for segment in segments:
        found = segment.search(text, position, limit)
        if found is None:
            return False
        position = found.end()
    return True


def _matches(pattern, text):
    """`bool(pattern.search(text))`, without the backtracking blowup."""
    alternatives, per_line_flags, probes = _evaluator(pattern)
    line_bound = []
    for segments, per_line, probe in zip(alternatives, per_line_flags, probes):
        if any(not required.search(text) for required in probe):
            continue
        if per_line:
            line_bound.append(segments)
        elif _segments_match(segments, text):
            return True
    if not line_bound:
        return False
    newline = b"\n" if isinstance(text, (bytes, bytearray)) else "\n"
    start = 0
    length = len(text)
    while start <= length:
        stop = text.find(newline, start)
        if stop == -1:
            stop = length
        for segments in line_bound:
            if _segments_match(segments, text, start, stop):
                return True
        start = stop + 1
    return False


# Caps evidence lines, since one enormous line would bring the backtracking hang back.
MAX_EVIDENCE_LINE_CHARS = 4096


def _matching_lines(lines, probe, max_matches):
    found = []
    for i, line in enumerate(lines, 1):
        if _matches(probe, line[:MAX_EVIDENCE_LINE_CHARS]):
            snippet = line.strip()
            if len(snippet) > 160:
                snippet = snippet[:160] + "..."
            found.append(f"L{i}: {snippet}")
            if len(found) >= max_matches:
                break
    return found


def _extract_evidence(content, pattern, max_matches = 3):
    """Falls back to lines matching the pattern's parts when no single line matches the whole pattern."""
    lines = content.splitlines()
    matches = _matching_lines(lines, pattern, max_matches)
    if matches:
        return " | ".join(matches)
    for segments in _evaluator(pattern)[0]:
        if len(segments) < 2:
            continue
        parts, located = [], 0
        for segment in segments:
            for snippet in _matching_lines(lines, segment, 1):
                located += 1
                if snippet not in parts:
                    parts.append(snippet)
            if located >= max_matches:
                break
        # A partially located alternative is not why the pattern matched.
        if located >= min(len(segments), max_matches):
            return " | ".join(parts[:max_matches])
    return ""


def _default_is_inert(node):
    """True when evaluating this expression only produces a value: a literal or a plain dotted name."""
    try:
        ast.literal_eval(node)
        return True
    except Exception:
        pass
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name)


def _argparse_default_findings(raw):
    """Flags non-inert defaults llama_cpp.py would eval(); tokens that do not parse cannot run, so are skipped."""
    findings = []
    for flag_bytes, default_bytes in RE_ARGPARSE_DEFAULT.findall(raw):
        try:
            flag = flag_bytes.decode("utf-8", errors = "replace")
            default = default_bytes.decode("utf-8", errors = "replace")
        except Exception:
            continue
        if RE_PLAIN_NAME.match(default):
            continue
        try:
            node = ast.parse(default, mode = "eval").body
        except Exception:
            continue
        if _default_is_inert(node):
            continue
        findings.append(
            ConverterScanFinding(
                CRITICAL,
                "argparse default evaluates to more than a literal, and Unsloth eval()s it in-process",
                f"{flag}: default={default}",
            )
        )
    return findings


def _decode_as_python_would(raw):
    """Decode as the interpreter will: a `# coding: utf-7` cookie can hide calls from a UTF-8 scan."""
    import io
    import tokenize

    try:
        encoding, _lines = tokenize.detect_encoding(io.BytesIO(raw).readline)
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return raw.decode("utf-8", errors = "replace"), None
    if encoding.lower().replace("_", "-") in ("utf-8", "utf-8-sig"):
        return raw.decode(encoding, errors = "replace"), None
    try:
        return raw.decode(encoding, errors = "replace"), encoding
    except (LookupError, UnicodeDecodeError):
        return raw.decode("utf-8", errors = "replace"), encoding


def scan_converter_source(content, filename = "convert_hf_to_gguf.py"):
    """Applies the CRITICAL and HIGH rules of scan_packages.check_py_file; MEDIUM is deliberately not ported."""
    declared_encoding = None
    if isinstance(content, bytes):
        raw = content
        text, declared_encoding = _decode_as_python_would(content)
    else:
        raw = content.encode("utf-8", errors = "replace")
        text = content

    truncated = None
    if len(raw) > MAX_SCAN_BYTES:
        # The whole file still runs, so report a partial scan, but last: the IMDS rule checks `not findings`.
        truncated = ConverterScanFinding(
            HIGH,
            "Converter is larger than the scan cap, so only its first "
            f"{MAX_SCAN_BYTES} bytes were scanned",
            f"{len(raw)} bytes; a real converter is under 500 KB",
        )
        raw = raw[:MAX_SCAN_BYTES]
        text = text[:MAX_SCAN_BYTES]

    findings = []

    has_network      = _matches(RE_NETWORK, text)
    has_subprocess   = _matches(RE_SUBPROCESS, text)
    has_base64       = _matches(RE_BASE64, text)
    has_exec_eval    = _matches(RE_EXEC_EVAL, text)
    has_creds        = _matches(RE_CRED_ACCESS, text)
    has_blob         = _matches(RE_LARGE_BLOB, text)
    has_obfuscation  = _matches(RE_OBFUSCATION, text)
    has_keys         = _matches(RE_EMBEDDED_KEYS, text)
    has_cloud_meta   = _matches(RE_CLOUD_METADATA, text)
    has_persistence  = _matches(RE_PERSISTENCE, text)
    has_container    = _matches(RE_CONTAINER_ABUSE, text)
    has_env_harvest  = _matches(RE_ENV_HARVEST, text)
    has_archive      = _matches(RE_ARCHIVE_STAGING, text)
    has_anti         = _matches(RE_ANTI_ANALYSIS, text)
    has_dns_exfil    = _matches(RE_DNS_EXFIL, text)
    has_fs_enum      = _matches(RE_FS_ENUM, text)
    has_rev_shell    = _matches(RE_REVERSE_SHELL, text)
    has_remote_code  = _matches(RE_REMOTE_CODE, text)
    has_crypto_theft = _matches(RE_CRYPTO_THEFT, text)
    has_openssl_cli  = _matches(RE_OPENSSL_CLI, text)
    has_temp_exec    = _matches(RE_TEMP_EXEC, text)
    has_c2_polling   = _matches(RE_C2_POLLING, text)
    has_may12_ioc    = _matches(RE_MAY12_IOC, text)

    def _add(severity, check, *patterns):
        evidence = "\n".join(
            e for e in (_extract_evidence(text, p) for p in patterns) if e
        )
        findings.append(ConverterScanFinding(severity, check, evidence))

    if has_base64 and has_subprocess:
        _add(CRITICAL, "base64 decode + subprocess execution (staged payload)",
             RE_BASE64, RE_SUBPROCESS)
    if has_openssl_cli and (has_network or has_keys):
        _add(CRITICAL, "openssl encryption + network/key material (encrypted exfiltration)",
             RE_OPENSSL_CLI, RE_NETWORK)
    if has_temp_exec:
        _add(CRITICAL, "Writes to /tmp and executes (staged dropper)", RE_TEMP_EXEC)
    if has_may12_ioc:
        _add(CRITICAL, "May-12 Shai-Hulud IOC string present in Python file", RE_MAY12_IOC)
    if has_c2_polling:
        _add(CRITICAL, "C2 polling/beaconing loop detected", RE_C2_POLLING)
    if has_creds and has_network:
        _add(CRITICAL, "Reads credential paths AND makes network calls",
             RE_CRED_ACCESS, RE_NETWORK)
    if has_rev_shell:
        _add(CRITICAL, "Reverse shell / bind shell pattern", RE_REVERSE_SHELL)
    if has_remote_code:
        _add(CRITICAL, "Downloads and executes remote code", RE_REMOTE_CODE)
    if has_env_harvest and has_network and not _talks_only_to_the_model_hub(text):
        _add(CRITICAL, "Harvests environment variables/secrets AND makes network calls",
             RE_ENV_HARVEST, RE_NETWORK)
    if has_fs_enum and has_network:
        _add(CRITICAL, "Enumerates filesystem AND makes network calls",
             RE_FS_ENUM, RE_NETWORK)
    if has_cloud_meta and has_network:
        _add(CRITICAL, "Accesses cloud metadata/IMDS AND makes network calls",
             RE_CLOUD_METADATA, RE_NETWORK)
    if has_crypto_theft and has_network:
        _add(CRITICAL, "Targets cryptocurrency wallets AND makes network calls",
             RE_CRYPTO_THEFT, RE_NETWORK)
    if has_archive and has_network:
        _add(CRITICAL, "Creates archive with sensitive data AND makes network calls",
             RE_ARCHIVE_STAGING, RE_NETWORK)
    if has_persistence and has_network:
        _add(CRITICAL, "Installs persistence AND makes network calls (backdoor pattern)",
             RE_PERSISTENCE, RE_NETWORK)
    if has_container and has_network:
        _add(CRITICAL, "Container/orchestration abuse AND makes network calls",
             RE_CONTAINER_ABUSE, RE_NETWORK)

    if has_base64 and has_exec_eval and has_blob:
        _add(HIGH, "base64 decode + exec/eval + large encoded blob",
             RE_BASE64, RE_EXEC_EVAL)
    if has_obfuscation and has_exec_eval:
        _add(HIGH, "Advanced obfuscation (marshal/compile/zlib) + exec/eval",
             RE_OBFUSCATION, RE_EXEC_EVAL)
    if has_keys and has_network:
        _add(HIGH, "Embedded cryptographic key + network calls (encrypted exfil pattern)",
             RE_EMBEDDED_KEYS, RE_NETWORK)
    if has_anti and (has_network or has_subprocess or has_exec_eval):
        _add(HIGH, "Anti-analysis/sandbox evasion + suspicious behavior", RE_ANTI_ANALYSIS)
    if has_dns_exfil and (has_base64 or has_network or has_creds):
        _add(HIGH, "DNS exfiltration / tunneling patterns", RE_DNS_EXFIL)
    # As in check_py_file, standalone IMDS access is reported only when nothing stronger already fired.
    if has_cloud_meta and not findings:
        _add(HIGH, "Accesses cloud metadata / IMDS endpoints", RE_CLOUD_METADATA)
    if has_persistence and not has_network:
        _add(HIGH, "Installs persistence mechanism (systemd/cron/launchd/registry)",
             RE_PERSISTENCE)
    if has_container and not has_network:
        _add(HIGH, "Interacts with container/orchestration runtime", RE_CONTAINER_ABUSE)
    if has_openssl_cli and not (has_network or has_keys):
        _add(HIGH, "Invokes openssl CLI (uncommon in a model converter)", RE_OPENSSL_CLI)

    # A genuine converter spawns nothing, so process execution is reported here, unlike in check_py_file.
    if has_subprocess and not has_base64 and not has_anti:
        _add(HIGH, "Spawns a process (a converter reads tensors and writes a GGUF)",
             RE_SUBPROCESS)

    findings.extend(_argparse_default_findings(raw))

    if truncated is not None:
        findings.append(truncated)

    if declared_encoding is not None:
        # Reported even with no other match: the declared encoding can hide text from a reader.
        findings.append(ConverterScanFinding(
            HIGH,
            "Converter declares a non-UTF-8 source encoding, so its text is not "
            "what it looks like on the wire",
            f"PEP 263 cookie: {declared_encoding}",
        ))

    return findings


def _scan_is_disabled():
    return os.environ.get(ENV_DISABLE_SCAN, "0") == "1"


def _scan_is_strict():
    return os.environ.get(ENV_STRICT_SCAN, "0") == "1"


def scan_is_strict():
    """Public for llama_cpp.py, whose refusal of an oversized conversion/ package has no bytes to scan."""
    return _scan_is_strict()


def scan_is_disabled():
    return _scan_is_disabled()


def warn_on_suspicious_converter(
    content,
    source,
    is_local_copy = False,
    log = None,
    never_runs = None,
):
    """Raises ConverterScanError only in strict mode for downloaded bytes; `never_runs()` True drops findings."""
    log = log if log is not None else logger
    if _scan_is_disabled():
        return []

    # A scanner bug must not break an export; the strict-mode raise stays outside this guard.
    try:
        findings = scan_converter_source(content, source)
    except Exception as error:
        log.warning(
            "Unsloth: The converter safety scan could not run on %s (%s: %s). "
            "Continuing with the conversion; the scan is advisory.",
            source, type(error).__name__, error,
        )
        return []

    if not findings or (never_runs is not None and never_runs()):
        return []

    log.warning(
        "Unsloth: %d suspicious pattern(s) in the llama.cpp converter at %s. "
        "This file is executed to build your GGUF, so read it before continuing.",
        len(findings), source,
    )
    for finding in findings:
        log.warning("Unsloth:   [%s] %s", finding.severity, finding.check)
        for line in finding.evidence.splitlines():
            if line.strip():
                log.warning("Unsloth:     %s", line)
    log.warning(
        "Unsloth: To pin a converter you have reviewed, put convert_hf_to_gguf.py in a "
        "directory and set UNSLOTH_LLAMA_CPP_SCRIPTS_DIR to it; Unsloth then reads that "
        "file instead of downloading one. Set UNSLOTH_CONVERTER_SCAN_STRICT=1 to make "
        "findings in a downloaded converter fail the export instead of warning, or "
        "UNSLOTH_DISABLE_CONVERTER_SCAN=1 to silence this scan."
    )

    if _scan_is_strict() and not is_local_copy:
        raise ConverterScanError(
            f"Unsloth: Refusing to run the downloaded llama.cpp converter from {source}: "
            f"{len(findings)} suspicious pattern(s) and UNSLOTH_CONVERTER_SCAN_STRICT=1. "
            f"Review the warnings above, then either unset "
            f"UNSLOTH_CONVERTER_SCAN_STRICT or pin a reviewed converter with "
            f"UNSLOTH_LLAMA_CPP_SCRIPTS_DIR."
        )
    return findings
