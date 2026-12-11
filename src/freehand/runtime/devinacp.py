"""ACP (Agent Client Protocol) client for the Devin CLI, stdlib-only.

Speaks JSON-RPC over stdio to `devin acp`. A private workspace and config keep Devin's own tools,
project hooks and local permissions separate from Freehand. Each prompt runs in a fresh ACP session,
so Freehand can edit its transcript between calls.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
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
        self.workspace = tempfile.TemporaryDirectory(prefix="freehand-devin-")
        root = Path(self.workspace.name)
        config = root / "config" / "devin"
        workdir = root / "workspace"
        self.cwd = str(workdir)
        env = {**os.environ, "APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME": str(config.parent)}
        try:
            config.mkdir(parents=True)
            workdir.mkdir()
            (config / "config.json").write_text(json.dumps({
                "permissions": {"deny": ["read", "write", "edit", "grep", "glob", "exec", "fetch", "mcp__*"]},
                "subagents_enabled": False,
                "read_config_from": dict.fromkeys(("agents_standard", "cursor", "windsurf", "claude",
                                                   "copilot", "codex", "kiro", "opencode", "zed", "cloud"), False),
            }), encoding="utf-8")
            self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, cwd=workdir, env=env)
        except OSError as exc:
            self.workspace.cleanup()
            raise ACPError(f"could not start devin acp: {exc}") from None
        self.timeout = timeout
        self.next_id = 0
        self.lines: queue.Queue = queue.Queue()
        # a reader thread with blocking readline: select() on the pipe fd deadlocks against Python's buffered
        # reader whenever one flush carries several lines, so buffering must happen exactly once, here.
        self.reader = threading.Thread(target=self._pump, name="devin-acp-reader", daemon=True)
        self.reader.start()
        try:
            init = self._request("initialize", {"protocolVersion": 1, "clientCapabilities": {}}, timeout=60)
            if init.get("protocolVersion") != 1:
                raise ACPError("Devin CLI does not support ACP protocol version 1")
            capabilities = (init.get("agentCapabilities") or {}).get("sessionCapabilities") or {}
            self.can_delete = capabilities.get("delete") is not None
        except BaseException:
            self.close()
            raise

    # ---- JSON-RPC plumbing ----

    def _send(self, message: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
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
                message = json.loads(line)
                if isinstance(message, dict):
                    return message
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
                reply = {"jsonrpc": "2.0", "id": message["id"]}
                if message["method"] == "session/request_permission":
                    options = (message.get("params") or {}).get("options") or []
                    reject = next((o["optionId"] for o in options if o.get("kind") == "reject_once"), None)
                    outcome = {"outcome": "selected", "optionId": reject} if reject else {"outcome": "cancelled"}
                    reply["result"] = {"outcome": outcome}
                else:
                    reply["error"] = {"code": -32601, "message": "Method not found"}
                self._send(reply)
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

    def new_session(self, effort: str | None = None, speed: str | None = None,
                    accept_model: Callable[[str], bool] | None = None) -> str:
        result = self._request("session/new", {"cwd": self.cwd, "mcpServers": []}, timeout=60)
        session_id = result.get("sessionId")
        if not session_id:
            raise ACPError("session/new returned no sessionId")
        try:
            self._request("session/set_mode", {"sessionId": session_id, "modeId": "ask"}, timeout=15)
            current_model = next((o.get("currentValue") for o in result.get("configOptions") or []
                                  if o.get("id") == "model"), None)
            if accept_model:
                if not current_model:
                    raise ACPError("Devin did not report the selected model")
                if not accept_model(current_model):
                    raise ACPError(f"Devin selected an unexpected model: {current_model}")
            for name, value in (("thought_level", effort), ("speed", speed)):
                if value is None:
                    continue
                current = next((o.get("currentValue") for o in result.get("configOptions") or [] if o["id"] == name),
                               None)
                if current != value:
                    result = self._request("session/set_config_option",
                                           {"sessionId": session_id, "configId": name, "value": value}, timeout=15)
                    if not any(o["id"] == name and o["currentValue"] == value for o in result.get("configOptions", [])):
                        raise ACPError(f"Devin did not apply {name}={value}")
        except ACPError:
            self.delete_session(session_id)
            raise
        return str(session_id)

    def prompt(self, session_id: str, text: str, on_chunk: Callable[[str], None] | None = None) -> dict[str, Any]:
        """One user message; returns {'text': str, 'stop_reason': str, 'usage': {...}}."""
        chunks: list[str] = []
        thoughts: list[str] = []

        def notify(message: dict[str, Any]) -> None:
            params = message.get("params") or {}
            if message["method"] != "session/update" or params.get("sessionId") != session_id:
                return
            update = params.get("update") or {}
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
        if not self.can_delete or self.proc.poll() is not None:
            return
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
        if self.proc.poll() is not None:
            self.reader.join(timeout=1)
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.workspace.cleanup()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
