# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Covers rl_environments.py: the allowlist alone bars __import__; _reject_dunder_access misses
bare-identifier match keywords; launch_openenv binds loopback, never adopts foreign /health."""

import contextlib
import functools
import http.server
import io
import multiprocessing
import os
import signal
import socket
import sys
import subprocess
import threading
import time
import types
from urllib.parse import urlsplit

import pytest
import requests

import unsloth_zoo.rl_environments as rl_env
from unsloth_zoo.rl_environments import create_locked_down_function


# --- the AST allowlist: attribute names that are not Attribute nodes ---------

MATCH_ESCAPES = [
    # The subclasses walk, one getattr at a time, with no Attribute anywhere.
    ("class", "    match (1,):\n        case object(__class__=t):\n            pass\n    return t\n"),
    ("subclasses", "    match A:\n        case object(__subclasses__=g):\n            pass\n    return g\n"),
    ("globals", "    match A:\n        case object(__globals__=g):\n            pass\n    return g\n"),
    # Private, not dunder: the same rule the Attribute check applies.
    ("private", "    match A:\n        case object(_os=g):\n            pass\n    return g\n"),
    # Frame walk names are denied by value, not by leading underscore.
    ("frame", "    match A:\n        case object(f_globals=g):\n            pass\n    return g\n"),
    # Nested inside a sequence pattern, so a shallow check would miss it.
    ("nested", "    match [A]:\n        case [object(__class__=t)]:\n            pass\n    return t\n"),
]


@pytest.mark.parametrize("name,body", MATCH_ESCAPES, ids = [n for n, _ in MATCH_ESCAPES])
def test_match_class_pattern_attribute_rejected(name, body):
    with pytest.raises(RuntimeError, match = "not allowed in generated code"):
        create_locked_down_function("def matmul(A, B):\n" + body)


def test_match_class_pattern_chain_cannot_reach_import():
    """The end to end escape: pattern getattrs recover the real builtins dict."""
    source = (
        "def matmul(A, B):\n"
        "    match (1,):\n"
        "        case object(__class__=t):\n"
        "            pass\n"
        "    match t:\n"
        "        case object(__base__=obj):\n"
        "            pass\n"
        "    match obj:\n"
        "        case object(__subclasses__=gs):\n"
        "            pass\n"
        "    return gs()\n"
    )
    with pytest.raises(RuntimeError, match = "not allowed in generated code"):
        create_locked_down_function(source)


# No rule is needed per binding form: reading a bound dunder back is an ast.Name that the Name rule refuses, and these cases fail if that ever changes.
BOUND_NAME_READS = [
    ("match capture", "    match A:\n        case [x] as __evil:\n            pass\n    return __evil\n"),
    ("match star", "    match A:\n        case [x, *__evil]:\n            pass\n    return __evil\n"),
    ("match rest", "    match A:\n        case {'a': x, **__evil}:\n            pass\n    return __evil\n"),
    ("except", "    try:\n        return A[0]\n    except IndexError as __evil:\n        return str(__evil)\n"),
    ("global", "    global __builtins__\n    __builtins__ = 1\n    return 0\n"),
    ("keyword", "    d = dict(__class__=1)\n    return __class__\n"),
    ("import alias", "    import math as __evil\n    return __evil.pi\n"),
    ("parameter", "    return __class__\n"),
]


@pytest.mark.parametrize("name,body", BOUND_NAME_READS, ids = [n for n, _ in BOUND_NAME_READS])
def test_reading_a_dunder_binding_is_rejected(name, body):
    """A dunder bound by any spelling is unusable, because the read is an ast.Name."""
    with pytest.raises(RuntimeError, match = "not allowed in generated code"):
        create_locked_down_function("def matmul(A, B):\n" + body)


# The flip side: each is a working program that a rule on the binding broke.
BOUND_NAME_FALSE_POSITIVES = [
    ("dict with a dunder key", "def f():\n    return dict(__class__ = 'label')\n", (), {"__class__": "label"}),
    ("unused dunder parameter", "def f(__class__ = None):\n    return 7\n", (), 7),
    ("star args", "def f(*__args):\n    return 7\n", (1, 2), 7),
    ("kwargs", "def f(**__kw):\n    return 7\n", (), 7),
    ("unused import alias", "def f():\n    import math as __m\n    return 7\n", (), 7),
    ("unused except capture", "def f():\n    try:\n        1 / 0\n    except ZeroDivisionError as __e:\n        return 7\n", (), 7),
    ("unused match capture", "def f(x):\n    match x:\n        case [v] as __w:\n            return v\n", ([7],), 7),
    ("unused match star", "def f(x):\n    match x:\n        case [v, *__r]:\n            return v\n", ([7, 8],), 7),
    ("unused match rest", "def f(x):\n    match x:\n        case {'v': v, **__r}:\n            return v\n", ({"v": 7, "o": 8},), 7),
]


@pytest.mark.parametrize(
    "name,source,args,expected", BOUND_NAME_FALSE_POSITIVES,
    ids = [n for n, _, _, _ in BOUND_NAME_FALSE_POSITIVES],
)
def test_binding_a_dunder_name_is_not_itself_refused(name, source, args, expected):
    """Binding reaches nothing, so refusing it only broke generated code that worked."""
    assert create_locked_down_function(source)(*args) == expected


# Deferred annotation evaluation and __match_args__ lookups, refused before the code runs.

DEFERRED_EVALUATION = [
    ("singledispatch", "def strategy(board):\n    import functools\n    return functools.singledispatch\n"),
    ("singledispatchmethod", "def strategy(board):\n    from functools import singledispatchmethod\n    return singledispatchmethod\n"),
    ("string_param", 'def strategy(board: "list") -> str:\n    return "W"\n'),
    ("string_return", 'def strategy(board) -> "str":\n    return "W"\n'),
    ("string_in_generic", 'def strategy(board: list["int"]):\n    return "W"\n'),
    ("string_local", 'def strategy(board):\n    move: "str" = "W"\n    return move\n'),
    ("rebound_literal", 'def strategy(board):\n    Literal = list\n    move: Literal["int"] = "W"\n    return move\n'),
    ("aliased_literal", 'def strategy(board):\n    from typing import List as Literal\n    move: Literal["int"] = "W"\n    return move\n'),
    ("string_nested_in_literal", 'def strategy(board):\n    from typing import Literal\n    move: Literal[list["int"]] = "W"\n    return move\n'),
    ("module_name_forward_ref", 'def strategy(board: "sys"):\n    return "W"\n'),
    ("private_forward_ref", 'def strategy(board: "_x"):\n    return "W"\n'),
    ("fullwidth_builtin_forward_ref", 'def strategy(board: "\uff45\uff56\uff41\uff4c"):\n    return "W"\n'),
    ("builtin_named_forward_ref", "def strategy(board):\n    class open:\n        pass\n    def g(x: 'open'):\n        return 1\n    return 'W'\n"),
    ("custom_class_positional", "def strategy(board):\n    class K:\n        pass\n    match board:\n        case K(a):\n            return a\n    return 'W'\n"),
]


@pytest.mark.parametrize("name,source", DEFERRED_EVALUATION, ids = [n for n, _ in DEFERRED_EVALUATION])
def test_deferred_evaluation_primitives_rejected(name, source):
    with pytest.raises((AttributeError, ImportError, RuntimeError)):
        create_locked_down_function(source)([[2, 0], [0, 2]])


def test_ordinary_annotations_and_literals_still_work():
    """Type hints a 2048 or sudoku strategy writes keep working, Literal included."""
    source = (
        "def strategy(board: list[list[int]]) -> Literal['W', 'A', 'S', 'D']:\n"
        "    from typing import Literal, Optional\n"
        "    import typing\n"
        "    best: Optional[str] = None\n"
        "    moves: list[typing.Literal['W', 'A']] = ['W', 'A']\n"
        "    for move in moves:\n"
        "        match board:\n"
        "            case list(rows) if rows:\n"
        "                best = move\n"
        "    return best or 'S'\n"
    )
    assert create_locked_down_function(source)([[2, 0], [0, 2]]) == "A"


def test_forward_reference_to_own_class_still_works():
    """Model-written helper classes annotate with their own quoted name."""
    source = (
        "def matmul(A, B):\n"
        "    class Matrix:\n"
        "        def __init__(self, rows):\n"
        "            self.rows = rows\n"
        "        def __mul__(self, other: 'Matrix') -> 'Matrix':\n"
        "            cols = list(zip(*other.rows))\n"
        "            return Matrix([[sum(a * b for a, b in zip(r, c)) for c in cols] for r in self.rows])\n"
        "    return (Matrix(A) * Matrix(B)).rows\n"
    )
    assert create_locked_down_function(source)([[1, 2]], [[3], [4]]) == [[11]]
    # A quoted name the code never defines is a NameError at most, never code.
    assert create_locked_down_function(
        "def matmul(A: 'Matrix', B) -> 'Matrix':\n    return A\n"
    )([[1]], [[2]]) == [[1]]


def test_forward_ref_evaluate_is_denied_where_it_exists():
    # 3.14 ForwardRef.evaluate runs its string with the real builtins.
    escape = (
        "def strategy(board):\n"
        "    import typing\n"
        "    return typing.get_args(typing.List['1 + 1'])[0].evaluate()\n"
    )
    own_method = (
        "def strategy(board):\n"
        "    class Board:\n"
        "        def evaluate(self):\n"
        "            return 'W'\n"
        "    return Board().evaluate()\n"
    )
    if sys.version_info >= (3, 14):
        with pytest.raises(RuntimeError, match = "evaluate"):
            create_locked_down_function(escape)([[2]])
    else:
        with pytest.raises(AttributeError):
            create_locked_down_function(escape)([[2]])
        assert create_locked_down_function(own_method)([[2]]) == "W"


def test_literal_through_typing_aliases_still_works():
    source = (
        "def strategy(board):\n"
        "    import typing as t\n"
        "    from typing import Literal as L\n"
        "    a: t.Literal['W', 'A'] = 'W'\n"
        "    b: L['S', 'D'] = 'S'\n"
        "    return a\n"
    )
    assert create_locked_down_function(source)([[2]]) == "W"


@pytest.mark.parametrize("rebind", ["int = object", "import os as int", "def int(): pass"])
def test_rebound_builtin_gets_no_positional_pattern_exemption(rebind):
    source = (
        "def strategy(board):\n"
        f"    {rebind}\n"
        "    match board:\n"
        "        case int(x):\n"
        "            return x\n"
        "    return 'W'\n"
    )
    with pytest.raises((ImportError, RuntimeError)):
        create_locked_down_function(source)([[2]])


def test_checker_only_uses_ast_nodes_present_on_this_python(monkeypatch):
    """Python 3.9 has no match or type-parameter nodes; the binding scan must not assume them."""
    for name in ("MatchAs", "MatchStar", "MatchMapping", "MatchClass", "TypeVar", "ParamSpec", "TypeVarTuple"):
        monkeypatch.delattr(rl_env.ast, name, raising=False)
    monkeypatch.setattr(rl_env, "_NAMED_BINDING_NODES", rl_env._ast_nodes("MatchAs", "MatchStar", "TypeVar"))
    monkeypatch.setattr(rl_env, "_MATCH_MAPPING_NODES", rl_env._ast_nodes("MatchMapping"))
    tree = rl_env.ast.parse("def strategy(board: list) -> str:\n    x: int = 1\n    return 'W'\n")
    bound, literal_names, typing_names = rl_env._bound_names(tree)
    assert {"strategy", "board", "x"} <= bound and "Literal" in literal_names and "typing" in typing_names



def test_ordinary_match_statements_still_work():
    """Public attributes, capture names and every benign pattern kind."""
    source = (
        "def matmul(A, B):\n"
        "    total = 0\n"
        "    for item in A:\n"
        "        match item:\n"
        "            case complex(real=r, imag=i):\n"
        "                total += int(r + i)\n"
        "            case {'score': s}:\n"
        "                total += s\n"
        "            case [head, *rest] as whole:\n"
        "                total += head + len(rest) + len(whole)\n"
        "            case int() | float():\n"
        "                total += int(item)\n"
        "            case _:\n"
        "                total += 1\n"
        "    return total\n"
    )
    matmul = create_locked_down_function(source)
    assert matmul([complex(2, 3), {"score": 4}, [1, 2, 3], 5, "x"], []) == 21


def test_ordinary_bindings_still_work():
    """Private and plain names bind as before; only dunders are refused."""
    source = (
        "def matmul(A, B):\n"
        "    import math as m\n"
        "    _total = 0\n"
        "    try:\n"
        "        _total += A[0]\n"
        "    except IndexError as error:\n"
        "        _total += len(str(error)) * 0\n"
        "    return int(m.floor(_total)) + sorted([2, 1], reverse=True)[0]\n"
    )
    assert create_locked_down_function(source)([5], []) == 7



class _HealthyHandler(http.server.BaseHTTPRequestHandler):
    """A local process that answers /health and nothing else, i.e. a squatter."""
    def do_GET(self):
        body = b"healthy"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def foreign_listener():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HealthyHandler)
    thread = threading.Thread(target = server.serve_forever, daemon = True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout = 5)


@pytest.fixture(autouse = True)
def no_leaked_children():
    """The launcher's registry is a module global, so isolate it per test."""
    registry = getattr(rl_env, "_OPENENV_CHILDREN", None)
    reserved = getattr(rl_env, "_OPENENV_RESERVED", None)
    for state in (registry, reserved):
        if state is not None: state.clear()
    yield
    for state in (registry, reserved):
        if state is not None: state.clear()


def _owned(child):
    """A registry entry is (child, spawning pid); the pid lets a forked worker tell a child it must not poll from a dead one, so the shape is a contract."""
    return (child, os.getpid())


def _entry_child(endpoint):
    entry = rl_env._OPENENV_CHILDREN.get(endpoint)
    return None if entry is None else entry[0]


class _DeadChild:
    """A uvicorn child that exited, e.g. because the port was already taken."""
    def poll(self): return 1


class _LiveChild:
    def poll(self): return None


class _DummyClient:
    def __init__(self, base_url): self.base_url = base_url


def _fake_launcher(monkeypatch, ports, child = None, bound = None):
    """Drive launch_openenv without a real uvicorn: fixed ports, fake child."""
    bound = set() if bound is None else bound
    calls = []

    def fake_popen(argv, **kwargs):
        calls.append(argv)
        if child is None or isinstance(child, _LiveChild):
            bound.add(int(argv[argv.index("--port") + 1]))
        return _LiveChild() if child is None else child

    queue = list(ports)
    monkeypatch.setattr(rl_env, "subprocess", types.SimpleNamespace(
        Popen = fake_popen, PIPE = subprocess.PIPE, DEVNULL = subprocess.DEVNULL,
    ))
    monkeypatch.setattr(rl_env, "random", types.SimpleNamespace(
        randint = lambda low, high: queue.pop(0) if queue else 65000,
    ))
    monkeypatch.setattr(rl_env, "is_port_open", lambda host, port: port in bound)
    monkeypatch.setattr(rl_env, "requests", types.SimpleNamespace(
        get = lambda url, **kwargs: types.SimpleNamespace(content = b"healthy"),
    ))
    monkeypatch.setattr(rl_env, "time", types.SimpleNamespace(sleep = lambda seconds: None))
    return calls


def test_server_binds_loopback_by_default(monkeypatch, tmp_path):
    """The bind address is what an unauthenticated peer needs; loopback denies it."""
    calls = _fake_launcher(monkeypatch, ports = [31517])
    port, client = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient,
    )
    assert port == 31517
    assert isinstance(client, _DummyClient)
    assert len(calls) == 1
    argv = calls[0]
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert "0.0.0.0" not in argv


def test_explicit_host_is_still_honoured(monkeypatch, tmp_path):
    """Widening the bind stays possible, but it is now recorded at the call site."""
    calls = _fake_launcher(monkeypatch, ports = [31519])
    port, client = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient,
        host = "0.0.0.0",
    )
    argv = calls[0]
    assert argv[argv.index("--host") + 1] == "0.0.0.0"
    # A wildcard bind is still dialled through a real address of its own family.
    assert client.base_url == f"http://127.0.0.1:{port}"


def test_foreign_listener_answering_healthy_is_not_adopted(foreign_listener, monkeypatch, tmp_path):
    """Seven bytes from a process we did not start must not become the environment."""
    stale_client = _DummyClient(base_url = f"http://localhost:{foreign_listener}")
    monkeypatch.setattr(rl_env, "subprocess", types.SimpleNamespace(
        Popen = lambda argv, **kwargs: _DeadChild(), PIPE = subprocess.PIPE, DEVNULL = subprocess.DEVNULL,
    ))
    monkeypatch.setattr(rl_env, "time", types.SimpleNamespace(sleep = lambda seconds: None))

    with pytest.raises(TimeoutError, match = "30 times"):
        rl_env.launch_openenv(
            port = foreign_listener,
            openenv_process = stale_client,
            working_directory = str(tmp_path),
            openenv_class = _DummyClient,
        )


def test_child_that_exited_is_not_confused_with_a_squatter(monkeypatch, tmp_path):
    """A dead child is detected instead of being waited on for 60 seconds."""
    calls = _fake_launcher(monkeypatch, ports = [], child = _DeadChild())
    with pytest.raises(TimeoutError, match = "30 times"):
        rl_env.launch_openenv(
            working_directory = str(tmp_path), openenv_class = _DummyClient,
        )
    assert len(calls) == 30


def test_our_own_live_child_is_reused(monkeypatch, tmp_path):
    """The reuse branch still works: no second uvicorn for a server we own."""
    calls = _fake_launcher(monkeypatch, ports = [31521])
    port, client = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient,
    )
    again_port, again_client = rl_env.launch_openenv(
        port = port, openenv_process = client,
        working_directory = str(tmp_path), openenv_class = _DummyClient,
    )
    assert (again_port, again_client) == (port, client)
    assert len(calls) == 1


# --- the readiness probe: an IPv6 bind must be probed over IPv6 --------------

@pytest.fixture
def ipv4_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(5)
    try:
        yield sock.getsockname()[1]
    finally:
        sock.close()


@pytest.fixture
def ipv6_listener():
    """A loopback listener reachable only over IPv6, as `--host ::1` gives."""
    if not socket.has_ipv6: pytest.skip("Python built without IPv6")
    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    try:
        sock.bind(("::1", 0))
    except OSError:
        sock.close()
        pytest.skip("No IPv6 loopback on this host")
    sock.listen(5)
    try:
        yield sock.getsockname()[1]
    finally:
        sock.close()


def test_ipv6_listener_is_probed_over_ipv6(ipv6_listener):
    """AF_INET sent every ::1 probe to 127.0.0.1, so the port read as closed."""
    assert rl_env.is_port_open("::1", ipv6_listener)
    # Whether localhost covers ::1 is the resolver's call (/etc/hosts may map only ip6-localhost); a dual-stack probe must not stop at the first refusal.
    dual_stack = any(
        info[0] == socket.AF_INET6
        for info in socket.getaddrinfo("localhost", ipv6_listener, type = socket.SOCK_STREAM)
    )
    if dual_stack: assert rl_env.is_port_open("localhost", ipv6_listener)


def test_ipv4_listener_still_probes_open(ipv4_listener):
    """The widened probe must not have cost the IPv4 path."""
    assert rl_env.is_port_open("127.0.0.1", ipv4_listener)
    assert rl_env.is_port_open("localhost", ipv4_listener)


def test_closed_port_is_still_closed():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    assert not rl_env.is_port_open("127.0.0.1", port)


def test_unresolvable_host_returns_false(monkeypatch):
    """Resolution failure is a closed port, not a gaierror out of the probe."""
    def boom(*args, **kwargs): raise socket.gaierror(-2, "Name or service not known")
    monkeypatch.setattr(rl_env.socket, "getaddrinfo", boom)
    assert not rl_env.is_port_open("unsloth-no-such-host.invalid", 9000)


def test_ipv6_host_is_bracketed_in_the_client_url(monkeypatch, tmp_path):
    """http://::1:9000 has no host and an unparseable port; RFC 3986 3.2.2."""
    calls = _fake_launcher(monkeypatch, ports = [31523])
    port, client = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient,
        host = "::1",
    )
    argv = calls[0]
    assert argv[argv.index("--host") + 1] == "::1"
    assert client.base_url == f"http://[::1]:{port}"
    assert urlsplit(client.base_url).hostname == "::1"
    assert urlsplit(client.base_url).port == port


def test_ipv6_wildcard_is_dialled_through_ipv6_loopback(monkeypatch, tmp_path):
    """asyncio sets IPV6_V6ONLY on every AF_INET6 listener, so `::` is not on 127.0.0.1."""
    calls = _fake_launcher(monkeypatch, ports = [31525])
    port, client = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient,
        host = "::",
    )
    assert calls[0][calls[0].index("--host") + 1] == "::"
    assert client.base_url == f"http://[::1]:{port}"


def test_asyncio_really_makes_an_ipv6_wildcard_listener_v6_only():
    """CPython base_events.create_server always calls setsockopt(IPPROTO_IPV6, IPV6_V6ONLY, True), whatever net.ipv6.bindv6only says."""
    if not socket.has_ipv6: pytest.skip("Python built without IPv6")
    import asyncio

    async def bind():
        server = await asyncio.start_server(lambda r, w: w.close(), "::", 0)
        try:
            sock = server.sockets[0]
            return sock.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY)
        finally:
            server.close()

    try:
        assert asyncio.run(bind()) == 1
    except OSError:
        pytest.skip("No IPv6 loopback on this host")


def test_ipv4_loopback_host_is_not_bracketed(monkeypatch, tmp_path):
    calls = _fake_launcher(monkeypatch, ports = [31527])
    port, client = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient,
        host = "127.0.0.1",
    )
    assert client.base_url == f"http://127.0.0.1:{port}"



def test_two_hosts_on_one_port_are_tracked_separately(monkeypatch, tmp_path):
    """A port-only key lost one of two live children and misassigned the other."""
    listening = set()
    spawned = []
    dialled = {"0.0.0.0": "127.0.0.1", "::": "::1"}

    def fake_popen(argv, **kwargs):
        host = argv[argv.index("--host") + 1]
        port = int(argv[argv.index("--port") + 1])
        spawned.append((host, port))
        # uvicorn on a wildcard answers on the loopback of that same family.
        listening.add((dialled.get(host, host), port))
        return _LiveChild()

    monkeypatch.setattr(rl_env, "subprocess", types.SimpleNamespace(
        Popen = fake_popen, PIPE = subprocess.PIPE, DEVNULL = subprocess.DEVNULL,
    ))
    monkeypatch.setattr(rl_env, "random", types.SimpleNamespace(randint = lambda a, b: 45000))
    monkeypatch.setattr(rl_env, "is_port_open", lambda host, port: (host, port) in listening)
    monkeypatch.setattr(rl_env, "requests", types.SimpleNamespace(
        get = lambda url, **kwargs: types.SimpleNamespace(content = b"healthy"),
    ))
    monkeypatch.setattr(rl_env, "time", types.SimpleNamespace(sleep = lambda seconds: None))

    port_v4, client_v4 = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient, host = "127.0.0.1",
    )
    port_v6, client_v6 = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient, host = "::",
    )
    assert port_v4 == port_v6 == 45000
    assert client_v4.base_url == "http://127.0.0.1:45000"
    assert client_v6.base_url == "http://[::1]:45000"
    assert len(spawned) == 2
    assert set(rl_env._OPENENV_CHILDREN) == {("127.0.0.1", 45000), ("::1", 45000)}


def test_ownership_does_not_transfer_between_addresses():
    """Our 127.0.0.1 child is not evidence that we own [::1] on the same port."""
    rl_env._OPENENV_CHILDREN[("127.0.0.1", 47000)] = _owned(_LiveChild())
    assert rl_env._openenv_child_alive("127.0.0.1", 47000)
    assert not rl_env._openenv_child_alive("::1", 47000)
    assert not rl_env._openenv_child_alive("localhost", 47000)


def test_exited_children_are_reaped_rather_than_retained(monkeypatch, tmp_path):
    """Holding the Popen suppresses the interpreter's own reap, so sweep instead."""
    rl_env._OPENENV_CHILDREN[("127.0.0.1", 48000)] = _owned(_DeadChild())
    rl_env._OPENENV_CHILDREN[("::1", 48001)] = _owned(_DeadChild())
    live = _LiveChild()
    rl_env._OPENENV_CHILDREN[("127.0.0.1", 48002)] = _owned(live)
    _fake_launcher(monkeypatch, ports = [49000])
    rl_env.launch_openenv(working_directory = str(tmp_path), openenv_class = _DummyClient)
    assert ("127.0.0.1", 48000) not in rl_env._OPENENV_CHILDREN
    assert ("::1", 48001) not in rl_env._OPENENV_CHILDREN
    assert _entry_child(("127.0.0.1", 48002)) is live


def test_probe_advances_past_a_family_the_host_cannot_open(monkeypatch):
    """A container without IPv6 raises EAFNOSUPPORT on socket(); try the next one."""
    reached = []

    class _Connected:
        def settimeout(self, timeout): pass
        def connect_ex(self, address):
            reached.append(address)
            return 0
        def close(self): pass

    def refuse_ipv6(family, socktype, proto):
        if family == socket.AF_INET6:
            raise OSError(97, "Address family not supported by protocol")
        return _Connected()

    monkeypatch.setattr(rl_env, "socket", types.SimpleNamespace(
        getaddrinfo = lambda *a, **k: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 9000, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 9000)),
        ],
        socket = refuse_ipv6,
        SOCK_STREAM = socket.SOCK_STREAM,
        AF_INET = socket.AF_INET, AF_INET6 = socket.AF_INET6,
        error = OSError, gaierror = socket.gaierror,
    ))
    assert rl_env.is_port_open("localhost", 9000)
    assert reached == [("127.0.0.1", 9000)]


# --- the registry is shared mutable state, so it needs a lock ------------------

class _SlowPollChild:
    """poll() calls waitpid, which releases the GIL; this models that window."""
    def __init__(self, dead = False): self.dead = dead
    def poll(self):
        time.sleep(0.0005)
        return 1 if self.dead else None


@contextlib.contextmanager
def _registry_guard():
    """Takes the module's registry lock when one exists rather than requiring it held; requiring it would raise and the test would pass by doing nothing."""
    lock = getattr(rl_env, "_OPENENV_CHILDREN_LOCK", None)
    if lock is None:
        yield
    else:
        with lock:
            yield


def test_reaping_survives_a_concurrent_launch():
    """Iterating while another thread registers raised 'dictionary changed size'."""
    for index in range(200):
        rl_env._OPENENV_CHILDREN[("127.0.0.1", 50000 + index)] = _owned(_SlowPollChild(dead = index % 2 == 0))
    errors = []

    def reap():
        try:
            rl_env._reap_exited_openenv_children()
        except BaseException as error:      # the failure mode is a RuntimeError
            errors.append(error)

    def register():
        for index in range(400):
            with _registry_guard():
                rl_env._OPENENV_CHILDREN[("::1", 60000 + index)] = _owned(_SlowPollChild())
            time.sleep(0.0001)

    reaper = threading.Thread(target = reap)
    registrar = threading.Thread(target = register)
    registrar.start(); reaper.start()
    reaper.join(); registrar.join()
    assert errors == [], f"reaping raised {errors!r}"
    assert all(child.poll() is None for child, _ in rl_env._OPENENV_CHILDREN.values())


def test_a_liveness_check_cannot_delete_another_threads_live_child():
    """get-poll-pop is check-then-mutate: the pop must not outlive the check."""
    endpoint = ("127.0.0.1", 51000)
    rl_env._OPENENV_CHILDREN[endpoint] = _owned(_SlowPollChild(dead = True))
    replacement = _SlowPollChild(dead = False)

    def check(): rl_env._openenv_child_alive(*endpoint)

    def replace():
        time.sleep(0.0002)                  # lands inside the checker's poll()
        with _registry_guard():
            rl_env._OPENENV_CHILDREN[endpoint] = _owned(replacement)

    checker = threading.Thread(target = check)
    replacer = threading.Thread(target = replace)
    checker.start(); replacer.start()
    checker.join(); replacer.join()
    assert _entry_child(endpoint) is replacement


def test_a_second_thread_cannot_spawn_onto_a_claimed_endpoint(monkeypatch, tmp_path):
    """A closed port does not mean no launch of ours is already heading for it."""
    port = 55000
    bound = set()
    spawned = []

    class _Binding:
        """Wins the port only if nothing has bound it yet, as uvicorn does."""
        def __init__(self, prt):
            self.won = prt not in bound
            if self.won: bound.add(prt)
        def poll(self): return None if self.won else 1

    def fake_popen(argv, **kwargs):
        child = _Binding(int(argv[argv.index("--port") + 1]))
        spawned.append(child)
        return child

    ports = iter([port, 55101, 55102, 55103])
    monkeypatch.setattr(rl_env, "subprocess", types.SimpleNamespace(
        Popen = fake_popen, PIPE = subprocess.PIPE, DEVNULL = subprocess.DEVNULL,
    ))
    monkeypatch.setattr(rl_env, "random", types.SimpleNamespace(
        randint = lambda low, high: next(ports, 55999),
    ))
    monkeypatch.setattr(rl_env, "is_port_open", lambda host, prt: prt in bound)
    monkeypatch.setattr(rl_env, "requests", types.SimpleNamespace(
        get = lambda url, **kwargs: types.SimpleNamespace(content = b"healthy"),
    ))
    monkeypatch.setattr(rl_env, "time", types.SimpleNamespace(sleep = lambda seconds: None))

    # Thread A has claimed the endpoint mid-spawn, so a second launch picking the same port must step aside rather than spawn a rival onto it.
    assert rl_env._reserve_openenv_endpoint("127.0.0.1", port)
    chosen, client = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient, host = "127.0.0.1",
    )
    assert chosen != port, "the second launch spawned onto a claimed endpoint"
    assert ("127.0.0.1", chosen) in rl_env._OPENENV_CHILDREN
    assert ("127.0.0.1", port) in rl_env._OPENENV_RESERVED


def test_abandoning_a_child_does_not_delete_another_launchs_record():
    """The dead-child path popped whatever was stored, not what it polled."""
    endpoint = ("127.0.0.1", 54000)
    other_live = _LiveChild()
    rl_env._OPENENV_CHILDREN[endpoint] = _owned(other_live)
    rl_env._release_openenv_endpoint(*endpoint, child = _DeadChild())
    assert _entry_child(endpoint) is other_live
    mine = _DeadChild()
    rl_env._OPENENV_CHILDREN[endpoint] = _owned(mine)
    rl_env._release_openenv_endpoint(*endpoint, child = mine)
    assert endpoint not in rl_env._OPENENV_CHILDREN


def test_a_failed_spawn_does_not_strand_the_reservation(monkeypatch, tmp_path):
    """A leaked claim would block that endpoint for the rest of the process."""
    def boom(argv, **kwargs): raise OSError(12, "Cannot allocate memory")
    monkeypatch.setattr(rl_env, "subprocess", types.SimpleNamespace(
        Popen = boom, PIPE = subprocess.PIPE, DEVNULL = subprocess.DEVNULL,
    ))
    monkeypatch.setattr(rl_env, "random", types.SimpleNamespace(randint = lambda low, high: 56000))
    monkeypatch.setattr(rl_env, "is_port_open", lambda host, port: False)
    monkeypatch.setattr(rl_env, "time", types.SimpleNamespace(sleep = lambda seconds: None))
    with pytest.raises(OSError):
        rl_env.launch_openenv(working_directory = str(tmp_path), openenv_class = _DummyClient)
    assert rl_env._OPENENV_RESERVED == set()


# --- readiness must come from OUR child, not from the port being open ----------

class _AnnouncingChild:
    """A uvicorn that writes its own startup log, like the real one."""
    def __init__(self, lines, alive = True):
        self.stderr = io.StringIO("".join(lines))
        self._alive = alive
    def poll(self): return None if self._alive else 1


def _squatter_launcher(monkeypatch, child, port, real_sleep = False):
    """The port reads as free at the availability check but a foreign process can take it before uvicorn's own bind, which this squatter simulates."""
    seen = {"checked": False}

    def probe(host, prt):
        if prt != port: return False
        if not seen["checked"]:
            seen["checked"] = True
            return False
        return True

    monkeypatch.setattr(rl_env, "subprocess", types.SimpleNamespace(
        Popen = lambda argv, **kwargs: child, PIPE = subprocess.PIPE, DEVNULL = subprocess.DEVNULL,
    ))
    monkeypatch.setattr(rl_env, "random", types.SimpleNamespace(randint = lambda a, b: port))
    monkeypatch.setattr(rl_env, "is_port_open", probe)
    monkeypatch.setattr(rl_env, "requests", types.SimpleNamespace(
        get = lambda url, **kwargs: types.SimpleNamespace(content = b'{"status":"healthy"}'),
    ))
    # Elapsed-time tests need a real sleep: stubbed out, the grace expires in microseconds before the child can announce, making the race untestable.
    monkeypatch.setattr(rl_env, "time", types.SimpleNamespace(
        sleep = (lambda seconds: time.sleep(0.001)) if real_sleep else (lambda seconds: None),
    ))


class _LosesTheBindChild:
    """Silent while alive, then reports the bind failure and exits; the old check kept readiness on the foreign socket while poll() still said alive."""
    def __init__(self, port, silent_seconds = 0.05):
        self._exited = threading.Event()

        def stream():
            time.sleep(silent_seconds)          # uvicorn starting, nothing said yet
            yield (
                f"ERROR:    [Errno 98] error while attempting to bind on address "
                f"('127.0.0.1', {port}): address already in use\n"
            )
            self._exited.set()

        self.stderr = stream()

    def poll(self): return 1 if self._exited.is_set() else None


def test_a_foreign_listener_is_not_adopted_while_our_child_starts(monkeypatch, tmp_path):
    """Port open + child alive is not proof the child opened the port."""
    child = _LosesTheBindChild(57000)
    _squatter_launcher(monkeypatch, child, 57000, real_sleep = True)
    # The grace must be generous enough that the child's own verdict lands first, as uvicorn reports a lost bind within milliseconds.
    monkeypatch.setattr(rl_env, "_UVICORN_BOUND_GRACE_TRIALS", 500)
    with pytest.raises(TimeoutError):
        rl_env.launch_openenv(
            working_directory = str(tmp_path), openenv_class = _DummyClient, host = "127.0.0.1",
        )
    assert ("127.0.0.1", 57000) not in rl_env._OPENENV_CHILDREN


def test_our_childs_own_announcement_is_what_readiness_waits_for(monkeypatch, tmp_path):
    """The legitimate path: uvicorn says it bound, and we believe our own child."""
    child = _AnnouncingChild(["INFO:     Uvicorn running on http://127.0.0.1:57001\n"])
    _squatter_launcher(monkeypatch, child, 57001)
    port, client = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient, host = "127.0.0.1",
    )
    assert port == 57001
    assert client.base_url == "http://127.0.0.1:57001"


def test_a_child_that_reports_losing_the_bind_is_abandoned(monkeypatch, tmp_path):
    """uvicorn says the address is taken, so the open port is somebody else's."""
    child = _AnnouncingChild(
        ["ERROR:    [Errno 98] error while attempting to bind on address "
         "('127.0.0.1', 57002): address already in use\n"],
    )
    _squatter_launcher(monkeypatch, child, 57002)
    with pytest.raises(TimeoutError):
        rl_env.launch_openenv(
            working_directory = str(tmp_path), openenv_class = _DummyClient, host = "127.0.0.1",
        )
    assert ("127.0.0.1", 57002) not in rl_env._OPENENV_CHILDREN


def test_an_unrecognised_startup_log_still_falls_back_to_the_open_port(monkeypatch, tmp_path):
    """Eliminating the race needs uvicorn --fd, which Windows lacks; an unrecognised startup log must not fail a launch, and a silent live child is accepted."""
    child = _AnnouncingChild(["INFO:     serving, probably, who can say\n"])
    _squatter_launcher(monkeypatch, child, 57003)
    port, client = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient, host = "127.0.0.1",
    )
    assert port == 57003


def test_child_stderr_is_drained_rather_than_left_to_fill(monkeypatch, tmp_path):
    """Nothing read the pipe before, so a chatty uvicorn could block on it."""
    chatty = ["INFO:     noise line %d\n" % index for index in range(500)]
    chatty.append("INFO:     Uvicorn running on http://127.0.0.1:57004\n")
    child = _AnnouncingChild(chatty)
    _squatter_launcher(monkeypatch, child, 57004)
    port, _ = rl_env.launch_openenv(
        working_directory = str(tmp_path), openenv_class = _DummyClient, host = "127.0.0.1",
    )
    assert port == 57004
    assert child.stderr.read() == "", "the pipe was not drained to the end"


def test_child_output_retention_is_bounded():
    """Draining must not trade pipe backpressure for an unbounded list and an OOM."""
    chatty = ["INFO:     application log line %d\n" % index for index in range(20000)]

    class _Chatty:
        def __init__(self): self.stderr = iter(chatty)
        def poll(self): return None

    watcher = rl_env._watch_openenv_child_output(_Chatty())
    deadline = time.time() + 5
    while len(watcher.tail) == 0 and time.time() < deadline:
        time.sleep(0.01)
    while time.time() < deadline:
        if watcher.tail and watcher.tail[-1] == chatty[-1]: break
        time.sleep(0.01)
    assert watcher.tail[-1] == chatty[-1], "the stream was not drained to the end"
    assert len(watcher.tail) <= 50, f"retained {len(watcher.tail)} lines, unbounded"


def test_a_flood_cannot_evict_the_announcement_before_it_is_read():
    """The verdict is latched by the reader, not re-scanned out of a lossy buffer."""
    lines = (
        ["INFO:     Uvicorn running on http://127.0.0.1:57005\n"]
        + ["INFO:     request %d\n" % index for index in range(5000)]
    )

    class _Flooding:
        def __init__(self): self.stderr = iter(lines)
        def poll(self): return None

    watcher = rl_env._watch_openenv_child_output(_Flooding())
    deadline = time.time() + 5
    while time.time() < deadline:
        if watcher.tail and watcher.tail[-1] == lines[-1]: break
        time.sleep(0.01)
    # The announcement has long since been evicted from the tail...
    assert not any("Uvicorn running on" in line for line in watcher.tail)
    # ...but the verdict survives it.
    assert watcher.bound


def _reuse_in_fork(endpoint, queue):
    """Runs in a forked child: ask whether the inherited entry is alive."""
    queue.put(rl_env._openenv_child_alive(*endpoint))


@pytest.mark.skipif(not hasattr(os, "fork"), reason = "no fork on this platform")
def test_a_forked_worker_does_not_call_the_parents_server_dead():
    """poll() in a forked worker gets ECHILD and CPython caches returncode 0, so the parent's live server reads as dead and every move spawns its own uvicorn."""
    # Not spawned here, so poll() is meaningless on it; the sleep outlives the asserts.
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    endpoint = ("127.0.0.1", 58000)
    try:
        rl_env._OPENENV_CHILDREN[endpoint] = _owned(holder)
        assert rl_env._openenv_child_alive(*endpoint), "wrong in the parent"

        context = multiprocessing.get_context("fork")
        queue = context.Queue()
        worker = context.Process(target = _reuse_in_fork, args = (endpoint, queue))
        worker.start()
        worker.join(60)
        assert queue.get(timeout = 10) is True, (
            "the forked worker called the parent's live server dead"
        )
        assert _entry_child(endpoint) is holder
    finally:
        holder.terminate()
        holder.wait(timeout = 10)


def test_a_dead_process_is_still_dead_off_process():
    """Fork-awareness must not become 'always alive': the pid probe has to bite."""
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait(timeout = 10)
    endpoint = ("127.0.0.1", 58001)
    # Claim a different owner so the off-process branch is the one under test.
    rl_env._OPENENV_CHILDREN[endpoint] = (gone, os.getpid() + 1)
    assert not rl_env._openenv_child_alive(*endpoint)


def test_the_liveness_probe_does_not_kill_what_it_probes():
    """On Windows os.kill with any signal but CTRL_C_EVENT or CTRL_BREAK_EVENT calls TerminateProcess, so os.kill(pid, 0) kills instead of probing."""
    alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert rl_env._openenv_pid_is_alive(alive.pid)
        # Probed twice, because one TerminateProcess is enough to end it.
        assert rl_env._openenv_pid_is_alive(alive.pid)
        assert alive.poll() is None, "the liveness probe killed the process"
    finally:
        alive.terminate()
        alive.wait(timeout = 10)


def _touch_registry_in_fork(queue):
    try:
        rl_env._reap_exited_openenv_children()
        queue.put("completed")
    except BaseException as error:
        queue.put(f"raised {type(error).__name__}")


@pytest.mark.skipif(not hasattr(os, "fork"), reason = "fork only")
def test_a_lock_held_at_fork_does_not_wedge_the_child():
    """fork copies a held lock but not the thread holding it (CPython bpo-6721), so without the after-fork hook the child blocks on its first registry call."""
    holding = threading.Event()
    release = threading.Event()

    def holder():
        with rl_env._OPENENV_CHILDREN_LOCK:
            holding.set()
            release.wait(30)

    thread = threading.Thread(target = holder, daemon = True)
    thread.start()
    assert holding.wait(5)
    try:
        context = multiprocessing.get_context("fork")
        queue = context.Queue()
        worker = context.Process(target = _touch_registry_in_fork, args = (queue,))
        worker.start()
        worker.join(20)
        alive = worker.is_alive()
        if alive: worker.terminate(); worker.join(5)
        assert not alive, "the forked child wedged on the lock it inherited locked"
        assert queue.get(timeout = 5) == "completed"
    finally:
        release.set()
        thread.join(5)


@pytest.mark.skipif(os.name == "nt", reason = "Windows has no zombie state")
def test_an_unreaped_process_is_not_alive():
    """A zombie still answers os.kill(pid, 0) though its port is free to bind, and a forked worker cannot reap the parent's uvicorn, so the state persists."""
    zombie = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        deadline = time.time() + 10
        while time.time() < deadline and not rl_env._openenv_pid_is_zombie(zombie.pid):
            time.sleep(0.05)
        assert rl_env._openenv_pid_is_zombie(zombie.pid), "never became a zombie"
        assert not rl_env._openenv_pid_is_alive(zombie.pid)
    finally:
        zombie.wait(timeout = 10)
    assert not rl_env._openenv_pid_is_alive(zombie.pid)



class _KillableChild:
    def __init__(self): self.killed = False
    def poll(self): return 1 if self.killed else None
    def kill(self): self.killed = True
    def wait(self, timeout = None): return 1


def test_unhealthy_child_is_stopped_before_retrying(monkeypatch, tmp_path):
    children, bound = [], set()
    def popen(argv, **kwargs):
        bound.add(int(argv[argv.index("--port") + 1]))
        children.append(_KillableChild())
        return children[-1]
    _fake_launcher(monkeypatch, ports = [31601, 31602], bound = bound)
    monkeypatch.setattr(rl_env.subprocess, "Popen", popen)
    health = iter([b"starting", b"healthy"])
    monkeypatch.setattr(rl_env, "requests", types.SimpleNamespace(
        get = lambda url, **kwargs: types.SimpleNamespace(content = next(health)),
    ))
    class _ClosableClient(_DummyClient):
        def close(self): pass
    port, client = rl_env.launch_openenv(working_directory = str(tmp_path), openenv_class = _ClosableClient)
    assert len(children) == 2
    assert children[0].killed and not children[1].killed
    assert ("127.0.0.1", 31601) not in rl_env._OPENENV_CHILDREN


def test_startup_timeout_stops_the_child(monkeypatch, tmp_path):
    child = _KillableChild()
    _fake_launcher(monkeypatch, ports = [31603])
    monkeypatch.setattr(rl_env.subprocess, "Popen", lambda argv, **kwargs: child)
    monkeypatch.setattr(rl_env, "is_port_open", lambda host, port: False)
    with pytest.raises(TimeoutError, match = "60 seconds"):
        rl_env.launch_openenv(working_directory = str(tmp_path), openenv_class = _DummyClient)
    assert child.killed
    assert rl_env._OPENENV_CHILDREN == {} and rl_env._OPENENV_RESERVED == set()


# --- a server in use must neither hang nor be dropped for one slow answer ------

# Stands in for uvicorn (CI has none): access log on stdout, the rest on stderr, the same announcement.
_FAKE_UVICORN = """
import http.server, sys, time
delays = []
class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/slow_next": delays[:] = [float(x) for x in query.split(",")]
        if path == "/noise":
            sys.stderr.buffer.write((b"\\x81\\xff" * 50 + b"\\n") * 3000)
            sys.stderr.buffer.flush()
        if path == "/health" and delays: time.sleep(delays.pop(0))
        print("INFO:", self.path, flush = True)
        self.send_response(200)
        self.send_header("Content-Length", "7")
        self.end_headers()
        self.wfile.write(b"healthy")
    def log_message(self, *args): pass
class Server(http.server.ThreadingHTTPServer):
    def handle_error(self, *args): pass # A client that stopped waiting
    def server_bind(self): self.socket.bind(self.server_address) # The stock one looks up the host name
if "broken" in sys.argv[1]: sys.exit("ModuleNotFoundError: No module named 'broken_env'")
host, port = sys.argv[sys.argv.index("--host") + 1], int(sys.argv[sys.argv.index("--port") + 1])
server = Server((host, port), Handler)
print(f"INFO:     Uvicorn running on http://{host}:{port}", file = sys.stderr, flush = True)
server.serve_forever()
"""


@pytest.fixture
def real_server(tmp_path):
    """Launch a real server process through launch_openenv; `started` lists every child it ever spawned."""
    (tmp_path / "uvicorn.py").write_text(_FAKE_UVICORN)
    launch = functools.partial(
        rl_env.launch_openenv, working_directory = str(tmp_path), environment = dict(os.environ),
        openenv_class = _DummyClient,
    )
    started, real_popen = [], subprocess.Popen
    def popen(*args, **kwargs):
        started.append(real_popen(*args, **kwargs))
        return started[-1]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rl_env.subprocess, "Popen", popen)
        port, client = launch()
        try:
            yield types.SimpleNamespace(launch = launch, port = port, client = client, started = started)
        finally:
            for child in started:
                child.kill()
                child.wait(timeout = 10)


def _slow_next(server, *delays):
    requests.get(f"{server.client.base_url}/slow_next?{','.join(map(str, delays))}", timeout = 30)


def test_the_access_log_cannot_block_the_server(real_server):
    """uvicorn logs each request to stdout, so an unread pipe hung it after about 1,000 normal ones."""
    with requests.Session() as session:
        for index in range(300):
            path = f"/step?{'x' * 400}"
            assert session.get(real_server.client.base_url + path, timeout = 20).content == b"healthy", index


def test_undecodable_stderr_does_not_stop_the_drain(real_server):
    for _ in range(2):
        assert requests.get(real_server.client.base_url + "/noise", timeout = 20).content == b"healthy"


def test_one_slow_health_answer_keeps_the_server(real_server):
    _slow_next(real_server, 0.4)
    assert real_server.launch(real_server.port, real_server.client) == (real_server.port, real_server.client)
    _slow_next(real_server, 1.5)
    assert real_server.launch(real_server.port, real_server.client) == (real_server.port, real_server.client)
    assert len(real_server.started) == 1


def test_a_server_given_up_on_is_stopped(real_server, monkeypatch):
    monkeypatch.setattr(rl_env, "_OPENENV_HEALTH_TIMEOUTS", (0.05, 0.1), raising = False)
    _slow_next(real_server, 3, 3)
    port, client = real_server.launch(real_server.port, real_server.client)
    assert port != real_server.port and client is not real_server.client
    first = real_server.started[0]
    assert first.wait(timeout = 10) is not None
    assert ("127.0.0.1", real_server.port) not in rl_env._OPENENV_CHILDREN


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason = "time_limit needs SIGALRM")
def test_the_time_limit_stops_a_slow_check_and_keeps_the_server(real_server):
    """requests turns the alarm's TimeoutError into its own read timeout, which must not count as a dead server."""
    _slow_next(real_server, 0.9, 0.9)
    with pytest.raises(BaseException, match = "Timed out"):
        with rl_env.time_limit(0.3):
            real_server.launch(real_server.port, real_server.client)
    assert real_server.started[0].poll() is None and len(real_server.started) == 1
    assert real_server.launch(real_server.port, real_server.client) == (real_server.port, real_server.client)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason = "time_limit needs SIGALRM")
def test_a_time_limit_in_the_last_health_request_keeps_the_server(real_server, monkeypatch):
    monkeypatch.setattr(rl_env, "_OPENENV_HEALTH_TIMEOUTS", (0.1, 5))
    _slow_next(real_server, 0.9, 0.9)
    with pytest.raises(BaseException, match = "Timed out"):
        with rl_env.time_limit(0.4):
            real_server.launch(real_server.port, real_server.client)
    assert real_server.started[0].poll() is None and len(real_server.started) == 1


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
@pytest.mark.parametrize("where", ["waiting", "client"])
def test_an_interrupted_launch_leaves_no_server(real_server, monkeypatch, error, where):
    def fail(*args, **kwargs): raise error()
    if where == "waiting":
        monkeypatch.setattr(rl_env, "time", types.SimpleNamespace(sleep = fail))
    else:
        real_server.launch.keywords["openenv_class"] = fail
    with pytest.raises(error):
        real_server.launch()
    assert len(real_server.started) == 2
    assert real_server.started[1].wait(timeout = 10) is not None
    assert list(rl_env._OPENENV_CHILDREN) == [("127.0.0.1", real_server.port)] and not rl_env._OPENENV_RESERVED
    assert real_server.started[0].poll() is None


def test_a_server_that_cannot_start_shows_its_error(real_server):
    with pytest.raises(TimeoutError, match = "30 times(?s:.*)No module named 'broken_env'"):
        real_server.launch(server = "broken:app")


def test_the_server_stops_when_its_process_exits_with_an_error(tmp_path):
    (tmp_path / "uvicorn.py").write_text(_FAKE_UVICORN)
    (tmp_path / "train.py").write_text("""
import importlib.util, os, sys, types
spec = importlib.util.spec_from_file_location("rl_env", sys.argv[1])
rl_env = importlib.util.module_from_spec(spec)
sys.modules["rl_env"] = rl_env
spec.loader.exec_module(rl_env)
port, _ = rl_env.launch_openenv(
    working_directory = sys.argv[2], environment = dict(os.environ), openenv_class = types.SimpleNamespace)
print("PORT", port, flush = True)
raise RuntimeError("training failed")
""")
    # No pipes: a server left behind would hold them open
    with open(tmp_path / "log", "w+") as log:
        code = subprocess.call(
            [sys.executable, str(tmp_path / "train.py"), rl_env.__file__, str(tmp_path)],
            stdout = log, stderr = log, timeout = 120,
        )
        log.seek(0)
        output = log.read()
    assert code == 1 and "training failed" in output, output
    port = int(output.split("PORT ")[1].split()[0])
    assert not rl_env.is_port_open("127.0.0.1", port)


def test_a_worker_giving_up_does_not_stop_its_parents_server(monkeypatch, tmp_path):
    """Recorded under another pid, the child is the parent's: not ours to kill, reap or unregister."""
    parents = _KillableChild()
    _fake_launcher(monkeypatch, ports = [31605])
    monkeypatch.setattr(rl_env, "_openenv_pid_is_alive", lambda pid: True)
    parents.pid = 1
    entry = rl_env._OPENENV_CHILDREN[("127.0.0.1", 31604)] = (parents, os.getpid() + 1)
    def get(url, **kwargs):
        if ":31604" in url: raise requests.exceptions.ReadTimeout()
        return types.SimpleNamespace(content = b"healthy")
    monkeypatch.setattr(rl_env, "requests", types.SimpleNamespace(get = get))
    port, _ = rl_env.launch_openenv(
        port = 31604, openenv_process = _DummyClient("x"), working_directory = str(tmp_path), openenv_class = _DummyClient,
    )
    assert port == 31605 and not parents.killed
    assert rl_env._OPENENV_CHILDREN[("127.0.0.1", 31604)] is entry
