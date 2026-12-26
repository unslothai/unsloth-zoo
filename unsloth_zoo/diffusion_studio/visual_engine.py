# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Drives llama-diffusion-gemma-visual-server over stdin/stdout; the GGUF embeds the tokenizer."""
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

CANVAS = 256
MIN_MAXTOK = 4 * CANVAS
RESTART_LIMIT_S = 600
EXIT_LIMIT_S = 60


class ContextOverflow(RuntimeError):
    """budget is the server's resolved MAXTOK."""

    def __init__(self, needed, budget):
        self.needed = int(needed)
        self.budget = int(budget)
        super().__init__(
            f"conversation needs {self.needed} tokens but the context budget is {self.budget}"
        )


class VisualServerCrashed(RuntimeError):
    """The visual server died mid-request; the caller respawns it and retries once if nothing was streamed."""


class DecodeFailed(RuntimeError):
    """The visual server could not run the model (`ERR gen`), in practice GPU out of memory."""


# Runs in the new process, then becomes the server: a preexec_fn makes Popen fork with every library's fork
# hooks, which can crash or hang the child of a process with many threads. exec keeps SIG_IGN, which Python sets.
_DIE_WITH_PARENT = """
import os, signal, sys
try:
    import ctypes
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
except Exception:
    pass
if os.getppid() != int(sys.argv[1]): sys.exit("the parent process is gone")
for name in ("SIGPIPE", "SIGXFSZ"): signal.signal(getattr(signal, name), signal.SIG_DFL)
try:
    os.execv(sys.argv[2], sys.argv[2:])
except OSError as error:
    sys.exit(f"cannot run {sys.argv[2]!r}: {error}")
"""


def _server_command(cmd):
    """Linux: SIGTERM the server when the parent dies, so a killed shim never orphans a GPU process."""
    if not sys.platform.startswith("linux") or not sys.executable or getattr(sys, "frozen", False):
        return cmd
    return [sys.executable, "-I", "-S", "-c", _DIE_WITH_PARENT, str(os.getpid()), *cmd]


def _resolve_bin(server_bin=None):
    cand = server_bin or os.environ.get("DG_VISUAL_BIN") or shutil.which("llama-diffusion-gemma-visual-server")
    if not cand or not os.path.exists(cand):
        raise RuntimeError(
            "llama-diffusion-gemma-visual-server not found. Set DG_VISUAL_BIN to the built binary "
            "(from llama.cpp), or put it on PATH."
        )
    return os.path.abspath(cand)


def _torch_cuda_lib_dir():
    """Windows ignores LD_LIBRARY_PATH: without torch/lib on PATH the child falls back to CPU (unsloth#6273)."""
    try:
        import torch
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    except Exception:
        return None
    if not os.path.isdir(torch_lib):
        return None
    try:
        has_cudart = any(
            f.lower().startswith("cudart64_") and f.lower().endswith(".dll")
            for f in os.listdir(torch_lib)
        )
    except OSError:
        return None
    return torch_lib if has_cudart else None


def _bundled_cuda_lib_dirs():
    """Linux/WSL nvidia-* wheel lib dirs (unsloth#6303); not torch/lib, whose libgomp can shadow system libs."""
    import sysconfig

    roots, dirs = [], []
    # Both roots are needed to cover non-standard-prefix and editable installs.
    roots.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    try:
        roots.append(sysconfig.get_paths()["purelib"])
    except Exception:
        pass
    for root in roots:
        nvidia = os.path.join(root, "nvidia")
        if not os.path.isdir(nvidia):
            continue
        for name in sorted(os.listdir(nvidia)):  # cu13 sorts ahead of cudnn/nccl/...
            lib = os.path.join(nvidia, name, "lib")
            if os.path.isdir(lib) and lib not in dirs:
                dirs.append(lib)
    return dirs


DEFAULT_NGL = 99


def _resolve_ngl(ngl = None, base_env = None):
    """Partial offload lets GGUFs above VRAM run (unsloth#7574)."""
    if ngl is not None:
        return max(0, int(ngl))
    raw = (os.environ if base_env is None else base_env).get("NGL")
    if raw is not None:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return DEFAULT_NGL


def _first_visible_gpu(mask):
    """A mask that hides every GPU is kept, so a hidden GPU is never used."""
    if mask is None:
        return "0"
    # CUDA stops at the first invalid entry, so a leading empty entry (",2") hides every GPU.
    first = mask.split(",")[0].strip()
    if first in ("", "-1"):
        return mask
    return first


def _build_subprocess_env(server_bin, gpu = None, maxtok = 0, ngl = None, base_env = None, os_name = None):
    """gpu=None keeps the first inherited CUDA_VISIBLE_DEVICES entry, else GPU 0; '' is CPU only."""
    name = os.name if os_name is None else os_name
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu) if gpu is not None else _first_visible_gpu(env.get("CUDA_VISIBLE_DEVICES"))
    env["NGL"] = str(_resolve_ngl(ngl, base_env))
    env["MAXTOK"] = str(maxtok)

    bin_dir = os.path.dirname(server_bin)
    ld_dirs = [bin_dir]
    if name != "nt":
        ld_dirs += _bundled_cuda_lib_dirs()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    if existing_ld:
        ld_dirs.append(existing_ld)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_dirs)

    if name == "nt":
        torch_lib = _torch_cuda_lib_dir()
        if torch_lib:
            env["PATH"] = torch_lib + os.pathsep + env.get("PATH", "")
    return env


def _canvas_maxtok(maxtok):
    """0 means auto-size: the canvas compute buffer grows about quadratically, so oversized values defer."""
    maxtok = int(maxtok)
    return maxtok if 0 < maxtok <= 8192 else 0


def _replace_request_file(req_path, req):
    """os.replace replaces a link planted at req_path; kept local to avoid importing torch."""
    directory = os.path.dirname(req_path) or "."
    descriptor, temporary_path = tempfile.mkstemp(
        prefix = f".{os.path.basename(req_path)}.", suffix = ".tmp", dir = directory,
    )
    try:
        with os.fdopen(descriptor, "w", encoding = "utf-8") as f:
            descriptor = None
            json.dump(req, f, ensure_ascii = False)
        os.replace(temporary_path, req_path)
    except BaseException:
        if descriptor is not None:
            try: os.close(descriptor)
            except OSError: pass
        try: os.remove(temporary_path)
        except OSError: pass
        raise


class VisualServer:

    def __init__(self, gguf, gpu=None, maxtok=0, server_bin=None, req_path=None, ngl=None):
        self.gguf = gguf
        self.server_bin = _resolve_bin(server_bin)
        self.maxtok_req = int(maxtok)
        req_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        # PID-derived names in /dev/shm or /tmp can be pre-empted; use a random 0700 dir.
        self._req_dir = None
        if req_path:
            self.req = req_path
        else:
            self._req_dir = tempfile.mkdtemp(prefix = "dg_visual_", dir = req_dir)
            self.req = os.path.join(self._req_dir, "request.json")
        try:
            self.env = _build_subprocess_env(self.server_bin, gpu=gpu, maxtok=_canvas_maxtok(maxtok), ngl=ngl)
            self.ngl = int(self.env["NGL"])
            self.p = None
            self.mid_reply = False
            self.decoded = False
            self.closed = False
            self._launch_lock = threading.Lock()
            self._launcher = ThreadPoolExecutor(max_workers=1)
            started = time.monotonic()
            self._spawn()
            self.restart_limit = max(RESTART_LIMIT_S, 3 * (time.monotonic() - started))
        except BaseException:
            # close() never runs when __init__ fails, so remove the request dir here or it leaks on every retry.
            if self._req_dir is not None:
                shutil.rmtree(self._req_dir, ignore_errors = True)
                self._req_dir = None
            raise

    def _launch(self):
        with self._launch_lock:
            if self.closed:
                raise RuntimeError("visual server is closed")
            self.p = subprocess.Popen(_server_command([self.server_bin, self.gguf]), stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, env=self.env, bufsize=1, text=True)

    def _spawn(self, limit=None):
        self.mid_reply = False
        # PR_SET_PDEATHSIG fires when the spawning thread ends, so never spawn from a request's own thread.
        self._launcher.submit(self._launch).result()
        # Only stdout is UTF-8: the server fopen()s the stdin request path, which is ANSI on Windows.
        self.p.stdout = io.TextIOWrapper(self.p.stdout.detach(), encoding="utf-8")
        watchdog = threading.Timer(limit, self.p.kill) if limit is not None else None
        if watchdog is not None:
            watchdog.daemon = True
            watchdog.start()
        try:
            line = self.p.stdout.readline().strip()
        finally:
            if watchdog is not None:
                watchdog.cancel()
        if not line.startswith("READY"):
            try:
                code = self.p.wait(timeout=5) if not line else self.p.poll()
            except subprocess.TimeoutExpired:
                code = None
            self.p.kill()
            raise RuntimeError(f"visual server failed to start: {line!r}, exit code {code}")
        # READY <n_vocab> <maxtok>: maxtok auto-fit to VRAM when MAXTOK=0; old servers omit it.
        parts = line.split()
        self.n_vocab = int(parts[1]) if len(parts) > 1 else 0
        self.maxtok = int(parts[2]) if len(parts) > 2 else int(self.env["MAXTOK"]) or self.maxtok_req

    def restart(self, limit=None):
        if self.p is not None:
            try:
                self.p.kill()
                self.p.wait(timeout=EXIT_LIMIT_S)
            except subprocess.TimeoutExpired:
                raise RuntimeError("the previous visual server did not exit, so its memory is still in use") from None
            except OSError:
                pass
        self._spawn(self.restart_limit if limit is None else limit)

    def recover(self, deadline):
        """Respawn after failed decode (Metal fails all later ones), smaller if none had worked; False: no size/time left"""
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        if self.decoded:
            self.decoded = False
        else:
            # The server may open more than it was asked for, so count down from the smaller of the two.
            current = min((n for n in (self.maxtok, int(self.env["MAXTOK"])) if n > 0), default=8192)
            smaller = min(current // 2, 8192) // CANVAS * CANVAS
            if smaller < MIN_MAXTOK:
                return False
            print(f"DiffusionGemma failed to decode with a {self.maxtok}-token context; "
                  f"retrying with {smaller}", flush=True)
            self.env["MAXTOK"] = str(smaller)
        self.restart(left)
        return True

    def _send(self, messages, n_blocks, seed, tools=None):
        if self.p is None or self.p.poll() is not None or self.mid_reply:
            self.restart()
        req = {"seed": int(seed), "n_blocks": int(n_blocks), "messages": messages}
        if tools:
            req["tools"] = tools
        # No symlink or FIFO: O_NONBLOCK misses a FIFO with an open reader, so fstat also checks.
        no_follow = getattr(os, "O_NOFOLLOW", 0)
        if not no_follow:
            # No atomic no-follow open here, and an lstat first is only a time of check.
            _replace_request_file(self.req, req)
        else:
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            flags |= no_follow
            flags |= getattr(os, "O_NONBLOCK", 0)
            descriptor = os.open(self.req, flags, 0o600)
            try:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    raise OSError(f"Unsloth: refusing to write the request at `{self.req}`: not a regular file.")
                with os.fdopen(descriptor, "w", encoding="utf-8") as f:
                    descriptor = None
                    json.dump(req, f, ensure_ascii=False)
            finally:
                if descriptor is not None:
                    os.close(descriptor)
        try:
            self.p.stdin.write(self.req + "\n")
            self.p.stdin.flush()
        except (BrokenPipeError, OSError):
            self.restart()
            self.p.stdin.write(self.req + "\n")
            self.p.stdin.flush()
        self.mid_reply = True

    def close(self):
        with self._launch_lock:
            self.closed = True
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()
        finally:
            if self._req_dir is not None:
                shutil.rmtree(self._req_dir, ignore_errors = True)
                self._req_dir = None


def _parse_stats(line):
    stats = {}
    for tok in line.split()[1:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        try:
            stats[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
        except ValueError:
            stats[k] = v
    return stats


def generate_visual(server, messages, seed=3407, max_blocks=8, on_frame=None, on_commit=None, on_stats=None, tools=None):
    """Returns reply; retries a pre-frame crash once, failed decodes at smaller contexts; ContextOverflow past budget."""
    progressed = {"emitted": False, "committed": False}

    def _frame(b, s, t, x):
        progressed["emitted"] = True
        if on_frame is not None:
            on_frame(b, s, t, x)

    def _commit(txt):
        progressed["emitted"] = progressed["committed"] = True
        if on_commit is not None:
            on_commit(txt)

    crashed, failed, deadline = False, None, None
    while True:
        try:
            reply = _generate_visual_once(server, messages, seed, max_blocks, _frame, _commit, on_stats, tools)
            server.decoded = True
            return reply
        except (DecodeFailed, VisualServerCrashed) as exc:
            if isinstance(exc, DecodeFailed):
                failed = exc
            # A crash while retrying a failed decode is the same shortage of memory.
            if failed is not None and not progressed["committed"]:
                if deadline is None:
                    deadline = time.monotonic() + server.restart_limit
                try:
                    retry = server.recover(deadline)
                except RuntimeError as cause:
                    raise failed from cause
                if not retry:
                    raise failed
                progressed["emitted"] = False
                continue
            server.restart()  # Restart even when re-raising, so the next turn works.
            if crashed or progressed["emitted"]:
                raise
            crashed = True


def _finish_reply(server):
    """`ERR toolong` is still followed by DONE: left unread, it ends the next request."""
    for line in iter(server.p.stdout.readline, ""):
        if line.rstrip("\n") == "DONE":
            server.mid_reply = False
            return


def _generate_visual_once(server, messages, seed, max_blocks, on_frame, on_commit, on_stats, tools=None):
    server._send(messages, max_blocks, seed, tools)

    full_text = ""
    while True:
        line = server.p.stdout.readline()
        if not line:
            raise VisualServerCrashed("visual server closed the stream")
        line = line.rstrip("\n")
        if line == "DONE":
            server.mid_reply = False
            break
        if line.startswith("ERR"):
            parts = line.split()
            kind = parts[1] if len(parts) >= 2 else ""
            if kind == "gen":
                # mid_reply stays set: the failed backend must be respawned before the next request.
                raise DecodeFailed(
                    f"DiffusionGemma failed to run with a {server.maxtok}-token context, most likely because the "
                    "GPU is out of memory. Close other GPU apps, or reload with a smaller quant or fewer GPU layers"
                )
            if kind == "toolong":
                _finish_reply(server)
                needed = int(parts[2]) if len(parts) > 2 else 0
                budget = int(parts[3]) if len(parts) > 3 else 0
                raise ContextOverflow(needed, budget)
            server.mid_reply = False
            raise RuntimeError(f"visual server error: {line}")
        if line.startswith("STATS"):
            if on_stats is not None:
                on_stats(_parse_stats(line))
            continue
        if line[:1] == "F":
            parts = line.split(" ", 4)            # F <block> <step> <total> <json-string>
            if len(parts) < 5:
                continue
            block, step, total = int(parts[1]), int(parts[2]), int(parts[3])
            if on_frame is not None:
                on_frame(block, step, total, json.loads(parts[4]))
        elif line[:1] == "C":
            parts = line.split(" ", 2)            # C <block> <json-string> (cumulative answer text)
            if len(parts) < 3:
                continue
            full_text = json.loads(parts[2])
            if on_commit is not None:
                on_commit(full_text)
    return full_text


if __name__ == "__main__":
    import sys, time
    gguf = sys.argv[1] if len(sys.argv) > 1 else "diffusion-gemma-Q8_0.gguf"
    prompt = sys.argv[2] if len(sys.argv) > 2 else "In one sentence, what is a transformer in ML?"
    blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    srv = VisualServer(gguf, gpu=os.environ.get("DG_GPU"))
    print("visual server ready, n_vocab=", srv.n_vocab, flush=True)
    n_frames = [0]

    def on_frame(b, s, t, text):
        n_frames[0] += 1
        if s % 5 == 0 or s == 1:
            print(f"  [F b{b} {s}/{t}] {text[:90]!r}", flush=True)

    t0 = time.time()
    reply = generate_visual(srv, [{"role": "user", "content": prompt}], seed=3407,
                            max_blocks=blocks, on_frame=on_frame,
                            on_commit=lambda s: print(f"  [commit] ...{s[-80:]!r}", flush=True))
    print(f"\nframes={n_frames[0]}  REPLY ({time.time()-t0:.1f}s):\n{reply}", flush=True)
    srv.close()
