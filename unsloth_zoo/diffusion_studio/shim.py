# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""OpenAI-compatible HTTP shim for DiffusionGemma; requests are serialized (the decoder is single-sequence)."""
import argparse
import asyncio
import atexit
import ipaddress
import json
import math
import os
import socket
import threading
import time
import uuid
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

from . import visual_engine as V

MODEL_ID = os.environ.get("DG_MODEL_ID", "diffusiongemma")
_PLAYER_TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "canvas_player.html")
# DG_ARTIFACT=1 also appends the replay HTML artifact.
_WANT_ARTIFACT = os.environ.get("DG_ARTIFACT", "") not in ("", "0", "false", "False", "no", "off")

DEFAULT_HOST = "127.0.0.1"
# In blocks of V.CANVAS tokens.
DEFAULT_MAX_BLOCKS = 64

app = FastAPI()
_STATE = {}          # server (VisualServer), player (html template str), host (bind address)
_LOCK = threading.Lock()


def _is_local_name(hostname):
    if not hostname:
        return False
    hostname = hostname.strip().lower().rstrip(".")
    if hostname in ("localhost", "localhost.localdomain"):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        pass
    # inet_aton parses shorthand like 127.1 as host_policy does; numeric IPs can't be rebound.
    try:
        return ipaddress.ip_address(socket.inet_ntoa(socket.inet_aton(hostname))).is_loopback
    except (OSError, ValueError):
        return False


def _hostname_of(value):
    """None if the value will not parse or has a user@ part, which is not Host syntax."""
    try:
        split = urlsplit(value)
        return None if "@" in (split.netloc or "") else split.hostname
    except ValueError:
        return None


@app.middleware("http")
async def _bind_to_local_caller(request, call_next):
    """Any web page can POST to loopback without preflight, and DNS rebinding makes the reply readable."""
    # Host check only when binding loopback; a deliberate --host 0.0.0.0 accepts any Host name.
    if _is_local_name(_STATE.get("host", DEFAULT_HOST)) and \
        not _is_local_name(_hostname_of("//" + (request.headers.get("host") or ""))):
        return JSONResponse({"error": "forbidden host"}, status_code = 403)
    for header in ("origin", "referer"):
        # Check every value: a repeated header can hide a foreign value behind a local one.
        for value in request.headers.getlist(header):
            if value and not _is_local_name(_hostname_of(value)):
                return JSONResponse({"error": "forbidden origin"}, status_code = 403)
    return await call_next(request)


def _close_server():
    """Terminates the visual-server child so a parent exit never orphans a GPU process; idempotent."""
    srv = _STATE.pop("server", None)
    if srv is not None:
        try:
            srv.close()
        except Exception:
            pass


atexit.register(_close_server)


def _chunk(cid, created, delta, finish=None):
    return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def _sse(obj):
    return f"data: {json.dumps(obj)}\n\n"


# The chat template uses <|channel>, but the model may also emit <think> when thinking is not templated.
_THOUGHT_MARKERS = (
    ("<|channel>thought", "<channel|>"),
    ("<think>", "</think>"),
)


def _split_thought_channels(full):
    """Returns (reasoning, content); an unterminated thought is all reasoning."""
    reasoning, content = [], []
    rest = full
    while True:
        best = None  # earliest start marker wins
        for start, end in _THOUGHT_MARKERS:
            i = rest.find(start)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, start, end)
        if best is None:
            content.append(rest)
            break
        i, start, end = best
        content.append(rest[:i])
        body = rest[i + len(start):]
        j = body.find(end)
        if j < 0:
            reasoning.append(body)
            break
        reasoning.append(body[:j])
        rest = body[j + len(end):]
    return "".join(reasoning).strip("\n"), "".join(content)


def _marker_holdback(full):
    """Length of a trailing partial marker to hold back: a block boundary can land mid-marker."""
    longest = 0
    for pair in _THOUGHT_MARKERS:
        for marker in pair:
            upper = min(len(marker) - 1, len(full))
            for k in range(upper, 0, -1):
                if full.endswith(marker[:k]):
                    longest = max(longest, k)
                    break
    return longest


def _timings_from_stats(stats):
    """Returns (timings, prompt_n, completion_n); no prompt tok/s, as there is no autoregressive prefill."""
    def rate(n, ms):
        return (n / ms * 1000.0) if ms > 0 else 0.0
    P = int(stats.get("prompt_n", 0))
    G = int(stats.get("predicted_n", 0))
    # Fall back to the older STATS names so an older visual server still reports non-zero timings.
    prep_ms   = float(stats.get("prompt_prepare_ms", stats.get("prompt_ms", 0.0)))
    wall_ms   = float(stats.get("wall_ms", stats.get("predicted_ms", 0.0)))
    decode_ms = float(stats.get("decode_ms", 0.0))
    steps     = int(stats.get("steps", 0))
    blocks    = int(stats.get("blocks", 0))
    canvas    = int(stats.get("canvas", 0))
    # wall_ms is end-to-end and includes visualization.
    eff_tps   = rate(canvas * blocks, wall_ms)   # effective: total canvas tokens generated / wall
    par_tps   = rate(canvas * steps,  wall_ms)   # in-step parallel: canvas / per_step (per_step = wall/steps)
    out_tps   = rate(G, wall_ms)                 # committed answer tokens the user received / wall
    timings = {
        # The headline speed is the in-step parallel rate, matching the CLI.
        "predicted_n": G,
        "predicted_ms": wall_ms,
        "predicted_per_second": par_tps,
        "cache_n": 0,
        "diffusion": True,
        "diffusion_blocks": blocks,
        "diffusion_steps": steps,
        "diffusion_canvas": canvas,
        "diffusion_prompt_n": P,
        "diffusion_prompt_prepare_ms": prep_ms,
        "diffusion_decode_ms": decode_ms,
        "diffusion_wall_ms": wall_ms,
        "diffusion_effective_tok_s": eff_tps,
        "diffusion_parallel_tok_s": par_tps,
        "diffusion_output_tok_s": out_tps,
        "diffusion_steps_per_second": rate(steps, wall_ms),
    }
    return timings, P, G


def _overflow_message(exc):
    return (
        f"This conversation needs {exc.needed} tokens but DiffusionGemma is running with a "
        f"{exc.budget}-token context. Start a new chat or shorten your message."
    )


def _max_blocks(body):
    mt = body.get("max_tokens") or body.get("max_completion_tokens") or 2048
    try:
        mt = int(mt)
    except (TypeError, ValueError):
        mt = 2048
    # Read per call so Studio can set DG_MAX_BLOCKS after import.
    try:
        ceiling = max(1, int(os.environ.get("DG_MAX_BLOCKS", "").strip()))
    except ValueError:
        ceiling = DEFAULT_MAX_BLOCKS
    asked = max(1, math.ceil(mt / V.CANVAS))
    return min(ceiling, asked), asked > ceiling


def _finish_reason(capped, max_blocks, stats):
    """Reports length only when our own block ceiling ended generation."""
    if not capped:
        return "stop"
    try:
        used = int(stats.get("blocks", 0))
    except (TypeError, ValueError):
        return "stop"
    return "length" if used >= max_blocks else "stop"


def _artifact(frames):
    if not frames:
        return ""
    # Escape </ so the JSON cannot close its <script> tag early.
    payload = json.dumps(frames, ensure_ascii=False).replace("</", "<\\/")
    doc = _STATE["player"].replace("__FRAMES_JSON__", payload)
    return "\n\n```html\n" + doc + "\n```\n"


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "created": 1700000000, "owned_by": "unsloth"}]}


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID}


def _tools_for_choice(tools, tool_choice):
    if isinstance(tool_choice, str) and tool_choice.lower() == "none":
        return None
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name")
        if name:
            return [t for t in tools or []
                    if isinstance(t, dict) and (t.get("function") or {}).get("name") == name] or None
    return tools


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    messages = body.get("messages", [])
    tools = _tools_for_choice(body.get("tools"), body.get("tool_choice"))
    stream = bool(body.get("stream", False))
    max_blocks, capped = _max_blocks(body)
    seed = int(body.get("seed", 3407))
    cid = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    srv = _STATE["server"]
    loop = asyncio.get_event_loop()

    if not stream:
        stats_box = {}
        def work():
            with _LOCK:
                return V.generate_visual(srv, messages, seed=seed, max_blocks=max_blocks,
                                         on_stats=stats_box.update, tools=tools)
        try:
            text = await loop.run_in_executor(None, work)
        except V.ContextOverflow as exc:
            return JSONResponse({
                "id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": _overflow_message(exc)},
                             "finish_reason": "length"}],
                "usage": {"prompt_tokens": exc.needed, "completion_tokens": 0, "total_tokens": exc.needed},
            })
        except V.DecodeFailed as exc:
            return JSONResponse({"error": {"message": str(exc), "type": "server_error"}}, status_code = 500)
        _, P, G = _timings_from_stats(stats_box)
        reasoning, content = _split_thought_channels(text)
        message = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning_content"] = reasoning
        return JSONResponse({
            "id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": _finish_reason(capped, max_blocks, stats_box)}],
            "usage": {"prompt_tokens": P, "completion_tokens": G, "total_tokens": P + G},
        })

    async def gen():
        q: asyncio.Queue = asyncio.Queue()
        frames = []
        stats_box = {}

        def on_frame(block, step, total, text):
            # Frames are transient, not committed text; the frontend drops them on commit.
            loop.call_soon_threadsafe(q.put_nowait, ("frame", (block, step, total, text)))
            if _WANT_ARTIFACT:
                frames.append({"b": block, "s": step, "t": total, "x": text})

        def on_commit(cumulative):
            loop.call_soon_threadsafe(q.put_nowait, ("delta", cumulative))

        def work():
            try:
                with _LOCK:
                    full = V.generate_visual(srv, messages, seed=seed, max_blocks=max_blocks,
                                             on_frame=on_frame, on_commit=on_commit,
                                             on_stats=stats_box.update, tools=tools)
                loop.call_soon_threadsafe(q.put_nowait, ("done", full))
            except V.ContextOverflow as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("overflow", exc))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("error", str(exc)))

        threading.Thread(target=work, daemon=True).start()
        yield _sse(_chunk(cid, created, {"role": "assistant"}))
        # Each channel diffs against what it already sent; a trailing partial marker waits for the next commit.
        sent_reasoning = ""
        sent_content = ""
        while True:
            kind, payload = await q.get()
            if kind == "frame":
                # Unsloth routes on the type tag; a strict OpenAI client sees a no-op chunk.
                block, step, total, text = payload
                yield _sse({**_chunk(cid, created, {}), "type": "diffusion_frame",
                            "block": block, "step": step, "total": total, "text": text})
                continue
            if kind in ("delta", "done"):
                if kind == "done":
                    reasoning, content = _split_thought_channels(payload)
                else:
                    cut = _marker_holdback(payload)
                    safe = payload[: len(payload) - cut] if cut else payload
                    reasoning, content = _split_thought_channels(safe)
                new_r = reasoning[len(sent_reasoning):]
                if new_r:
                    yield _sse(_chunk(cid, created, {"reasoning_content": new_r}))
                    sent_reasoning = reasoning
                new_c = content[len(sent_content):]
                if new_c:
                    yield _sse(_chunk(cid, created, {"content": new_c}))
                    sent_content = content
                if kind == "done":
                    if _WANT_ARTIFACT:
                        art = _artifact(frames)
                        if art:
                            yield _sse(_chunk(cid, created, {"content": art}))
                    # llama-server-style usage and timings chunk with empty choices, for Unsloth's stat tooltip.
                    timings, P, G = _timings_from_stats(stats_box)
                    yield _sse({"id": cid, "object": "chat.completion.chunk", "created": created,
                                "model": MODEL_ID, "choices": [],
                                "usage": {"prompt_tokens": P, "completion_tokens": G,
                                          "total_tokens": P + G},
                                "timings": timings})
                    yield _sse(_chunk(cid, created, {},
                                      finish=_finish_reason(capped, max_blocks, stats_box)))
                    yield "data: [DONE]\n\n"
                    return
            elif kind == "overflow":
                yield _sse(_chunk(cid, created, {"content": "\n[" + _overflow_message(payload) + "]"},
                                  finish="length"))
                yield "data: [DONE]\n\n"
                return
            else:  # error
                yield _sse(_chunk(cid, created, {"content": f"\n[engine error: {payload}]"}, finish="stop"))
                yield "data: [DONE]\n\n"
                return

    return StreamingResponse(gen(), media_type="text/event-stream")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--gpu", default=os.environ.get("DG_GPU"))
    ap.add_argument("--maxtok", type=int, default=0,
                    help="per-turn context budget; 0 = auto-size the largest that fits VRAM")
    ap.add_argument("--ngl", type=int, default=None,
                    help="layers to offload to GPU; omit for all, 0 for CPU-only. Lower this when "
                         "the model does not fit VRAM (else the load OOMs in cudaMalloc)")
    args = ap.parse_args()

    _STATE["host"] = args.host
    with open(_PLAYER_TEMPLATE, encoding="utf-8") as player_template:
        _STATE["player"] = player_template.read()
    print(f"loading {args.gguf} on GPU {V._first_visible_gpu(os.environ.get('CUDA_VISIBLE_DEVICES')) if args.gpu is None else args.gpu} (optimized visual decoder) ...", flush=True)
    _STATE["server"] = V.VisualServer(args.gguf, gpu=args.gpu, maxtok=args.maxtok, ngl=args.ngl)
    print(f"gpu layers (NGL) = {_STATE['server'].ngl}", flush=True)
    print(f"DiffusionGemma OpenAI shim ready on http://{args.host}:{args.port}  (model={MODEL_ID})",
          flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
