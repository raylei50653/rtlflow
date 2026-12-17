"""OpenAI-compatible gateway between ACE-RTL and llama-server.

ACE-RTL's three roles (generator / reflector / coordinator) all speak the
NVIDIA-API chat-completions dialect. Pointing NVIDIA_BASE_URL here lets one
local model serve every role, while the gateway:

  * reads the role from the model name (``nvidia/rtlflow-<role>``) and applies
    that role's sampling and thinking switch from config.toml;
  * drops provider-only fields and caps max_tokens;
  * streams the upstream response back unchanged, while tapping it into
    ``<run>/llm/<call>.{content,reasoning}.txt`` (live, for the TUI) and one
    ``llm_start`` / ``llm_end`` event per call in ``<run>/events.jsonl``.

Run standalone:  .venv/bin/python -m rtlflow.gateway --run-dir runs/x --port 9940
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import re
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

from rtlflow import config
from rtlflow.events import EventLog

MODEL_PREFIX = "nvidia/rtlflow-"
ROLES = ("generator", "reflector", "coordinator", "agent")  # agent: a pi session driving its own tools
PROVIDER_ONLY_FIELDS = ("reasoning_budget", "reasoning_effort")


def role_model_name(role: str) -> str:
    """Model name to hand ACE-RTL for a role. It must start with nvidia/ to pass ACE's provider check."""
    return MODEL_PREFIX + role


def role_of(model: str) -> str:
    m = re.fullmatch(r"nvidia/rtlflow-(\w+)", model or "")
    return m.group(1) if m and m.group(1) in ROLES else "generator"


class Gateway:
    def __init__(self, upstream: str, run_dir: Path | None, events: EventLog | None = None) -> None:
        self.upstream = upstream.rstrip("/")
        self.run_dir = run_dir
        self.events = events or EventLog(run_dir / "events.jsonl" if run_dir else None)
        self.roles: dict[str, dict[str, Any]] = config.get("llm", "roles", {})
        self.max_tokens = int(config.get("llm", "max_tokens", 16384))
        self.timeout = aiohttp.ClientTimeout(total=float(config.get("llm", "request_timeout_s", 1800)))
        self.seq = itertools.count(1)
        self.session: aiohttp.ClientSession | None = None
        self.active: dict[str, dict[str, Any]] = {}

    # -- request shaping ---------------------------------------------------
    def shape(self, body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        role = role_of(body.get("model", ""))
        rc = self.roles.get(role, {})
        for key in ("temperature", "top_p", "top_k", "presence_penalty", "min_p"):
            if key in rc:
                body[key] = rc[key]
        kwargs = dict(body.get("chat_template_kwargs") or {})
        kwargs.pop("force_nonempty_content", None)
        if "thinking" in rc:
            kwargs["enable_thinking"] = bool(rc["thinking"])
        body["chat_template_kwargs"] = kwargs
        for key in PROVIDER_ONLY_FIELDS:
            body.pop(key, None)
        requested = int(body.get("max_tokens") or self.max_tokens)
        body["max_tokens"] = min(requested, self.max_tokens)
        if body.get("stream"):
            body["stream_options"] = {"include_usage": True}
        return role, body

    # -- handlers ----------------------------------------------------------
    async def chat(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        role, body = self.shape(body)
        call_id = f"{time.strftime('%H%M%S')}-{next(self.seq):04d}-{role}"
        prompt_chars = sum(len(str(m.get("content") or "")) for m in body.get("messages", []))
        meta = {"id": call_id, "role": role, "prompt_chars": prompt_chars, "max_tokens": body["max_tokens"],
                "thinking": body["chat_template_kwargs"].get("enable_thinking"), "t0": time.time()}
        self.active[call_id] = meta
        self.events.emit("llm_start", **{k: v for k, v in meta.items() if k != "t0"})
        tap = Tap(self.run_dir / "llm" / call_id if self.run_dir else None)
        status, err = 0, None
        try:
            assert self.session is not None
            async with self.session.post(f"{self.upstream}/chat/completions", json=body) as up:
                status = up.status
                if up.status != 200 or not body.get("stream"):
                    raw = await up.read()
                    if up.status == 200:
                        tap.feed_payload(json.loads(raw))
                    else:
                        err = raw[:500].decode(errors="replace")
                    return web.Response(status=up.status, body=raw, content_type="application/json")
                resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream",
                                                               "Cache-Control": "no-cache"})
                await resp.prepare(request)
                async for line in up.content:
                    await resp.write(line)
                    tap.feed_sse_line(line)
                await resp.write_eof()
                return resp
        except (aiohttp.ClientConnectionError, asyncio.TimeoutError) as exc:
            status, err = 503, f"service unavailable: llama-server connection error: {exc!r}"
            return web.json_response({"error": {"message": err}}, status=503)
        finally:
            tap.close()
            self.active.pop(call_id, None)
            self.events.emit("llm_end", id=call_id, role=role, status=status, error=err,
                             seconds=round(time.time() - meta["t0"], 2), **tap.summary())

    async def passthrough_get(self, request: web.Request) -> web.Response:
        assert self.session is not None
        try:
            async with self.session.get(f"{self.upstream}/{request.match_info['tail']}") as up:
                return web.Response(status=up.status, body=await up.read(), content_type="application/json")
        except aiohttp.ClientConnectionError as exc:
            return web.json_response({"error": {"message": f"connection error: {exc!r}"}}, status=503)

    async def status(self, _request: web.Request) -> web.Response:
        now = time.time()
        return web.json_response({"upstream": self.upstream, "active": [
            {**{k: v for k, v in m.items() if k != "t0"}, "elapsed": round(now - m["t0"], 1)} for m in self.active.values()]})

    # -- lifecycle ---------------------------------------------------------
    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/rtlflow/status", self.status)
        app.router.add_get("/v1/{tail:.*}", self.passthrough_get)

        async def on_startup(_app: web.Application) -> None:
            self.session = aiohttp.ClientSession(timeout=self.timeout)

        async def on_cleanup(_app: web.Application) -> None:
            if self.session:
                await self.session.close()

        app.on_startup.append(on_startup)
        app.on_cleanup.append(on_cleanup)
        return app


class Tap:
    """Collect content/reasoning/usage from a chat-completions response, mirroring text to files."""

    def __init__(self, stem: Path | None) -> None:
        self.content_chars = 0
        self.reasoning_chars = 0
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] = {}
        self.timings: dict[str, Any] = {}
        self.tool_calls = 0
        self._files: dict[str, Any] = {}
        self._stem = stem
        if stem:
            stem.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, kind: str, text: str) -> None:
        if not text:
            return
        if kind == "content":
            self.content_chars += len(text)
        else:
            self.reasoning_chars += len(text)
        if self._stem is None:
            return
        f = self._files.get(kind)
        if f is None:
            f = self._files[kind] = open(f"{self._stem}.{kind}.txt", "a", encoding="utf-8", buffering=1)
        f.write(text)

    def _meta(self, payload: dict[str, Any]) -> None:
        if payload.get("usage"):
            self.usage = payload["usage"]
        if payload.get("timings"):
            self.timings = payload["timings"]

    def feed_sse_line(self, line: bytes) -> None:
        text = line.decode("utf-8", errors="replace").strip()
        if not text.startswith("data:"):
            return
        data = text[5:].strip()
        if not data or data == "[DONE]":
            return
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            return
        self._meta(payload)
        for choice in payload.get("choices") or []:
            delta = choice.get("delta") or {}
            self._write("reasoning", delta.get("reasoning_content") or "")
            self._write("content", delta.get("content") or "")
            if delta.get("tool_calls"):
                self.tool_calls += 1
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]

    def feed_payload(self, payload: dict[str, Any]) -> None:
        self._meta(payload)
        for choice in payload.get("choices") or []:
            msg = choice.get("message") or {}
            self._write("reasoning", msg.get("reasoning_content") or "")
            self._write("content", msg.get("content") or "")
            self.finish_reason = choice.get("finish_reason")

    def summary(self) -> dict[str, Any]:
        t = self.timings
        return {
            "finish_reason": self.finish_reason,
            "content_chars": self.content_chars,
            "reasoning_chars": self.reasoning_chars,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.usage.get("prompt_tokens", t.get("prompt_n")),
            "completion_tokens": self.usage.get("completion_tokens", t.get("predicted_n")),
            "cached_tokens": t.get("cache_n"),
            "prefill_tps": round(t["prompt_per_second"], 1) if t.get("prompt_per_second") else None,
            "decode_tps": round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None,
        }

    def close(self) -> None:
        for f in self._files.values():
            f.close()


async def serve(gateway: Gateway, host: str, port: int) -> web.AppRunner:
    runner = web.AppRunner(gateway.app(), access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    return runner


def bound_port(runner: web.AppRunner) -> int:
    for site in runner.sites:
        server = getattr(site, "_server", None)
        if server and server.sockets:
            return server.sockets[0].getsockname()[1]
    raise RuntimeError("gateway is not listening")


def main() -> int:
    parser = argparse.ArgumentParser(description="rtlflow LLM gateway")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9940)
    args = parser.parse_args()
    gw = Gateway(config.get("llm", "base_url"), args.run_dir)
    web.run_app(gw.app(), host=args.host, port=args.port, access_log=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
