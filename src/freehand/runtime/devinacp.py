"""ACP (Agent Client Protocol) client for the Devin CLI, stdlib-only.

Speaks JSON-RPC over stdio to `devin acp --agent-type summarizer`: the one Devin agent type that has no tools,
so the model cannot act on the machine by itself. Each prompt runs in a fresh ACP session, which keeps the
caller free to rewrite history between calls (Freehand edits its own transcript; nothing is cached client-side).
"""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
import time
from typing import Any, Callable


class ACPError(Exception):
    """A transport or protocol problem with the Devin ACP server."""


def devin_binary() -> str | None:
    return shutil.which("devin")


class DevinACPClient:
    """One persistent `devin acp` process; synchronous caller, one prompt at a time."""

    def __init__(self, model: str | None = None, timeout: float = 480):
        binary = devin_binary()
        if not binary:
            raise ACPError("devin CLI is not installed or not on PATH")
        argv = [binary, "acp", "--process-model", "in-process"]
        if model:
            argv += ["--model", model]
        try:
            self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL)
        except OSError as exc:
            raise ACPError(f"could not start devin acp: {exc}") from None
        self.timeout = timeout
        self.next_id = 0
        self.lines: queue.Queue = queue.Queue()
        # a reader thread with blocking readline: select() on the pipe fd deadlocks against Python's buffered
        # reader whenever one flush carries several lines, so buffering must happen exactly once, here.
        self.reader = threading.Thread(target=self._pump, name="devin-acp-reader", daemon=True)
        self.reader.start()
        self._request("initialize", {"protocolVersion": 1, "clientCapabilities": {}}, timeout=60)

    # ---- JSON-RPC plumbing ----

    def _send(self, message: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise ACPError(f"devin acp process is not writable: {exc}") from None

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self.lines.put(line)
        except (OSError, ValueError):
            pass
        self.lines.put(None)                              # EOF sentinel: the process ended or the pipe broke

    def _read_line(self, deadline: float) -> dict[str, Any] | None:
        """One JSON-RPC message, or None on timeout. ACPError when the process dies."""
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            try:
                line = self.lines.get(timeout=min(left, 1.0))
            except queue.Empty:
                if self.proc.poll() is not None and not self.reader.is_alive():
                    raise ACPError(f"devin acp exited with code {self.proc.returncode}")
                continue
            if line is None:
                self.lines.put(None)                      # keep the sentinel visible to later readers
                raise ACPError(f"devin acp exited with code {self.proc.poll()}")
            try:
                return json.loads(line)
            except ValueError:
                continue                                  # tolerate noise on stdout rather than desynchronizing

    def _request(self, method: str, params: dict[str, Any], timeout: float | None = None,
                 on_notification: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        self.next_id += 1
        want = self.next_id
        self._send({"jsonrpc": "2.0", "id": want, "method": method, "params": params})
        deadline = time.monotonic() + (timeout or self.timeout)
        while True:
            message = self._read_line(deadline)
            if message is None:
                raise ACPError(f"timed out waiting for {method} ({timeout or self.timeout:.0f}s)")
            if "method" in message and "id" in message:
                # a server->client request: permission to run one of Devin's own tools. Always rejected:
                # the model must ask the harness (in text) instead of acting by itself.
                self._send({"jsonrpc": "2.0", "id": message["id"],
                            "result": {"outcome": {"outcome": "rejected"}}})
                continue
            if message.get("id") == want:
                if "error" in message:
                    error = message["error"]
                    detail = error.get("data") or error.get("message") or str(error)
                    raise ACPError(f"{method}: {detail}")
                return message.get("result") or {}
            if on_notification and "method" in message:
                on_notification(message)

    # ---- sessions ----

    def new_session(self, cwd: str) -> str:
        result = self._request("session/new", {"cwd": cwd, "mcpServers": []}, timeout=60)
        session_id = result.get("sessionId")
        if not session_id:
            raise ACPError("session/new returned no sessionId")
        try:
            # smart mode, not ask: ask mode's read-only framing makes the model refuse to emit tool_call
            # blocks at all, while here permission requests for its own tools are still always rejected.
            self._request("session/set_mode", {"sessionId": session_id, "modeId": "smart"}, timeout=15)
        except ACPError:
            pass
        return str(session_id)

    def prompt(self, session_id: str, text: str, on_chunk: Callable[[str], None] | None = None) -> dict[str, Any]:
        """One user message; returns {'text': str, 'stop_reason': str, 'usage': {...}}."""
        chunks: list[str] = []
        thoughts: list[str] = []

        def notify(message: dict[str, Any]) -> None:
            update = (message.get("params") or {}).get("update") or {}
            kind = update.get("sessionUpdate")
            if kind == "agent_message_chunk":
                piece = str((update.get("content") or {}).get("text") or "")
                if piece:
                    chunks.append(piece)
                    if on_chunk:
                        on_chunk(piece)
            elif kind == "agent_thought_chunk":
                piece = str((update.get("content") or {}).get("text") or "")
                if piece:
                    thoughts.append(piece)

        result = self._request("session/prompt",
                               {"sessionId": session_id, "prompt": [{"type": "text", "text": text}]},
                               on_notification=notify)
        usage = result.get("usage") or {}
        return {"text": "".join(chunks), "reasoning": "".join(thoughts),
                "stop_reason": str(result.get("stopReason") or "end_turn"),
                "usage": {"prompt": int(usage.get("inputTokens") or 0),
                          "completion": int(usage.get("outputTokens") or 0),
                          "cached": int(usage.get("cachedReadTokens") or 0),
                          "cache_create": int(usage.get("cachedWriteTokens") or 0)}}

    def delete_session(self, session_id: str) -> None:
        try:
            self._request("session/delete", {"sessionId": session_id}, timeout=10)
        except ACPError:
            pass                                          # best effort: the process exits with us anyway

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
