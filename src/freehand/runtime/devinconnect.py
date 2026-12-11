"""Devin CLI's Connect-RPC model endpoint, stdlib-only.

This is an interoperability client for the same local Devin/Windsurf account credential that the Devin CLI uses.
It never prints or persists the credential. The protocol is undocumented upstream; keep the wire details isolated
here so the provider can be removed or replaced without touching the transcript format.
"""
from __future__ import annotations

import gzip
import json
import os
import secrets
import struct
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Iterator

DEFAULT_HOST = "https://server.codeium.com"
CLIENT_VERSION = "3000.16.16"
MAX_OUTPUT_TOKENS = 128000
MAX_CONNECT_FRAME = 64 << 20


class DevinError(Exception):
    """A Devin endpoint or credential problem."""


class DevinHTTPError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.body = body


def load_api_key() -> str | None:
    """DEVIN_API_KEY, else the Devin CLI's own credential store."""
    key = os.environ.get("DEVIN_API_KEY", "").strip()
    if key:
        return key
    data = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local/share"))
    path = Path(os.environ.get("DEVIN_CREDENTIALS") or (data / "devin" / "credentials.toml"))
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, raw = line.partition("=")
            if not sep or name.strip() != "windsurf_api_key":
                continue
            raw = raw.strip()
            try:
                value = json.loads(raw)
            except ValueError:
                value = raw.strip('"')
            if isinstance(value, str) and value:
                return value
    except (OSError, UnicodeError):
        pass
    return None


# ---- protobuf wire primitives ------------------------------------------------------------------------------------- #

def varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def tag(field: int, wire: int) -> bytes:
    return varint((field << 3) | wire)


def vfield(field: int, value: int) -> bytes:
    return tag(field, 0) + varint(value)


def sfield(field: int, value: str) -> bytes:
    data = value.encode("utf-8")
    return tag(field, 2) + varint(len(data)) + data


def mfield(field: int, body: bytes) -> bytes:
    return tag(field, 2) + varint(len(body)) + body


def f64field(field: int, value: float) -> bytes:
    return tag(field, 1) + struct.pack("<d", value)


def read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise DevinError("truncated protobuf varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
        if shift >= 70:
            raise DevinError("oversized protobuf varint")


def iter_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    out: list[tuple[int, int, Any]] = []
    pos = 0
    while pos < len(buf):
        wire_tag, pos = read_varint(buf, pos)
        field, wire = wire_tag >> 3, wire_tag & 7
        if field < 1 or field > 0x1FFFFFFF:
            raise DevinError(f"invalid protobuf field {field}")
        if wire == 0:
            value, pos = read_varint(buf, pos)
        elif wire == 1:
            if pos + 8 > len(buf):
                raise DevinError("truncated fixed64")
            value, pos = buf[pos:pos + 8], pos + 8
        elif wire == 2:
            size, pos = read_varint(buf, pos)
            if pos + size > len(buf):
                raise DevinError(f"truncated protobuf field {field}")
            value, pos = buf[pos:pos + size], pos + size
        elif wire == 5:
            if pos + 4 > len(buf):
                raise DevinError("truncated fixed32")
            value, pos = buf[pos:pos + 4], pos + 4
        else:
            raise DevinError(f"unsupported protobuf wire type {wire}")
        out.append((field, wire, value))
    return out


# ---- request encoding --------------------------------------------------------------------------------------------- #

def metadata(api_key: str, version: str | None = None) -> bytes:
    version = version or os.environ.get("DEVIN_CLIENT_VERSION") or CLIENT_VERSION
    system = {"darwin": "darwin", "win32": "windows"}.get(os.sys.platform, "linux")
    return b"".join([
        sfield(1, "devin-cli"), sfield(2, version), sfield(3, api_key), sfield(4, "en"), sfield(5, system),
        sfield(7, version), sfield(12, "chisel"), sfield(28, "chisel"), sfield(31, secrets.token_hex(366))])


def encode_image(image: tuple[str, str]) -> bytes:
    return sfield(1, image[0]) + sfield(2, image[1])


def encode_tool_call(call: dict[str, str]) -> bytes:
    return sfield(1, call.get("id", "")) + sfield(2, call.get("name", "")) + sfield(3, call.get("args", ""))


def encode_message(message: dict[str, Any]) -> bytes:
    approx = max(1, len(message.get("text", "")) // 4)
    parts = [vfield(2, int(message["source"])), sfield(3, message.get("text", "")), vfield(4, approx), vfield(5, 1)]
    if message.get("tool_error"):
        parts.append(vfield(9, 1))
    if message.get("tool_call_id"):
        parts.append(sfield(7, message["tool_call_id"]))
    for call in message.get("tool_calls") or []:
        parts.append(mfield(6, encode_tool_call(call)))
    for image in message.get("images") or []:
        parts.append(mfield(10, encode_image(image)))
    thinking = message.get("thinking")
    if thinking:
        parts.append(sfield(11, thinking.get("text", "")))
        if thinking.get("signature"):
            parts.append(sfield(12, thinking["signature"]))
        if thinking.get("redacted"):
            parts.append(vfield(13, 1))
        if thinking.get("signature_type"):
            parts.append(sfield(18, thinking["signature_type"]))
    return b"".join(parts)


def encode_tool(tool: dict[str, Any]) -> bytes:
    params = tool.get("parameters") or {}
    if not isinstance(params, str):
        params = json.dumps(params, separators=(",", ":"))
    return sfield(1, tool.get("name", "")) + sfield(2, tool.get("description", "")) + sfield(3, params)


def completion_config(max_tokens: int | None) -> bytes:
    if not max_tokens or max_tokens <= 0 or max_tokens > MAX_OUTPUT_TOKENS:
        max_tokens = MAX_OUTPUT_TOKENS
    return b"".join([vfield(1, 1), vfield(2, max_tokens), vfield(3, 400), f64field(5, 1.0), vfield(7, 40),
                     f64field(8, 0.95)])


def build_request(api_key: str, payload: dict[str, Any], ids: dict[str, str]) -> bytes:
    parts = [mfield(1, metadata(api_key))]
    if payload.get("system"):
        parts.append(sfield(2, payload["system"]))
    for message in payload.get("messages") or []:
        parts.append(mfield(3, encode_message(message)))
    trajectory = sfield(1, ids["trajectory"]) + vfield(3, 4) + vfield(4, 14)
    parts += [vfield(7, 5), mfield(8, completion_config(payload.get("max_tokens")))]
    for tool in payload.get("tools") or []:
        parts.append(mfield(10, encode_tool(tool)))
    parts += [mfield(15, trajectory), sfield(16, ids["cascade"]), vfield(20, 1), sfield(21, payload["selector"])]
    return b"".join(parts)


def connect_frame(body: bytes, compress: bool = False) -> bytes:
    flags = 0
    if compress:
        body = gzip.compress(body)
        flags |= 1
    return bytes([flags]) + len(body).to_bytes(4, "big") + body


def upstream_headers(api_key: str, content_type: str) -> dict[str, str]:
    return {"Content-Type": content_type, "Connect-Protocol-Version": "1",
            "Authorization": "Basic " + api_key + "-" + api_key}


# ---- response decoding -------------------------------------------------------------------------------------------- #

def decode_tool_call(body: bytes) -> tuple[dict[str, str] | None, str]:
    ident = name = args = ""
    for field, wire, value in iter_fields(body):
        if wire != 2:
            continue
        if field == 1:
            ident = value.decode("utf-8", "replace")
        elif field == 2:
            name = value.decode("utf-8", "replace")
        elif field == 3:
            args = value.decode("utf-8", "replace")
    if ident and name:
        return {"id": ident, "name": name, "args": args}, ""
    return None, args


def decode_usage_stats(body: bytes) -> dict[str, int] | None:
    out = {"prompt": 0, "completion": 0, "cache_create": 0, "cached": 0}
    seen = False
    for field, wire, value in iter_fields(body):
        if wire != 0:
            continue
        seen = True
        if field == 2:
            out["prompt"] = value
        elif field == 3:
            out["completion"] = value
        elif field == 4:
            out["cache_create"] = value
        elif field == 5:
            out["cached"] = value
    return out if seen else None


def decode_usage_dimensions(body: bytes) -> dict[str, int] | None:
    out = {"prompt": 0, "completion": 0, "cache_create": 0, "cached": 0}
    seen = False
    for field, wire, group in iter_fields(body):
        if field != 2 or wire != 2:
            continue
        metric = ""
        value = 0.0
        try:
            inner = iter_fields(group)
        except DevinError:
            continue
        for gfield, gwire, gvalue in inner:
            if gfield == 5 and gwire == 2:
                metric = gvalue.decode("utf-8", "replace")
            elif gfield == 4 and gwire == 2:
                try:
                    dims = iter_fields(gvalue)
                except DevinError:
                    continue
                for dfield, dwire, dvalue in dims:
                    if dfield == 2 and dwire == 5 and len(dvalue) == 4:
                        value = struct.unpack("<f", dvalue)[0]
        if not metric:
            continue
        seen = True
        number = int(value + 0.5)
        if metric == "input_tokens":
            out["prompt"] = number
        elif metric == "output_tokens":
            out["completion"] = number
        elif "cached" in metric or "cache_read" in metric:
            out["cached"] = number
        elif "cache_creation" in metric:
            out["cache_create"] = number
    return out if seen else None


def finish_name(value: int) -> str:
    if value == 10:
        return "tool_calls"
    if value == 11:
        return "content_filter"
    if value in (7, 13):
        return "error"
    if value in (1, 3, 5, 9):
        return "length"
    return "stop"


def decode_chat_frame(body: bytes) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    signature = ""
    signature_type = ""
    for field, wire, value in iter_fields(body):
        if field == 3 and wire == 2 and value:
            events.append({"kind": "text", "text": value.decode("utf-8", "replace")})
        elif field == 9 and wire == 2 and value:
            events.append({"kind": "reasoning", "text": value.decode("utf-8", "replace")})
        elif field == 11 and wire == 0 and value:
            events.append({"kind": "redacted"})
        elif field == 10 and wire == 2:
            signature = value.decode("utf-8", "replace")
        elif field == 21 and wire == 2:
            signature_type = value.decode("utf-8", "replace")
        elif field == 6 and wire == 2:
            call, delta = decode_tool_call(value)
            if call:
                events.append({"kind": "tool_call", "call": call})
            elif delta:
                events.append({"kind": "tool_call", "call": {"args": delta}})
        elif field == 5 and wire == 0:
            events.append({"kind": "finish", "finish": finish_name(value)})
        elif field == 7 and wire == 2:
            usage = decode_usage_stats(value)
            if usage:
                events.append({"kind": "usage", "usage": usage})
        elif field == 28 and wire == 2:
            usage = decode_usage_dimensions(value)
            if usage:
                events.append({"kind": "usage", "usage": usage})
    if signature or signature_type:
        events.append({"kind": "signature", "signature": signature, "signature_type": signature_type})
    return events


def stream_chat(api_key: str, payload: dict[str, Any], ids: dict[str, str], host: str | None = None,
                timeout: float = 480) -> Iterator[dict[str, Any]]:
    """Yield decoded upstream events for one GetChatMessage streaming call."""
    host = (host or os.environ.get("DEVIN_HOST") or DEFAULT_HOST).rstrip("/")
    framed = connect_frame(build_request(api_key, payload, ids), compress=True)
    request = urllib.request.Request(host + "/exa.api_server_pb.ApiServerService/GetChatMessage", data=framed,
                                     method="POST", headers=upstream_headers(api_key, "application/connect+proto"))
    request.add_header("Connect-Content-Encoding", "gzip")
    request.add_header("Connect-Accept-Encoding", "gzip")
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read(8192).decode("utf-8", "replace")
        raise DevinHTTPError(exc.code, body) from None
    with response:
        saw_eos = False
        while True:
            header = response.read(5)
            if not header:
                if saw_eos:
                    return
                raise DevinError("stream ended without EOS trailer")
            if len(header) != 5:
                raise DevinError("truncated connect frame header")
            flags = header[0]
            size = int.from_bytes(header[1:], "big")
            if flags & ~0x03:
                raise DevinError(f"unsupported connect frame flags {flags}")
            if size > MAX_CONNECT_FRAME:
                raise DevinError(f"connect frame exceeds {MAX_CONNECT_FRAME} bytes")
            payload_bytes = response.read(size)
            if len(payload_bytes) != size:
                raise DevinError("truncated connect frame")
            if flags & 1:
                payload_bytes = gzip.decompress(payload_bytes)
            if flags & 2:
                saw_eos = True
                try:
                    trailer = json.loads(payload_bytes or b"{}")
                except ValueError:
                    trailer = {}
                error = trailer.get("error") if isinstance(trailer, dict) else None
                if error:
                    raise DevinError(str(error.get("message") or error.get("code") or "upstream error"))
                return
            for event in decode_chat_frame(payload_bytes):
                yield event


def fetch_model_uids(api_key: str, host: str | None = None, timeout: float = 30) -> list[str]:
    """Selectable model UIDs from GetCliModelConfigs, in server order."""
    host = (host or os.environ.get("DEVIN_HOST") or DEFAULT_HOST).rstrip("/")
    body = mfield(1, metadata(api_key))
    request = urllib.request.Request(host + "/exa.api_server_pb.ApiServerService/GetCliModelConfigs", data=body,
                                     method="POST", headers=upstream_headers(api_key, "application/proto"))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read(16 << 20)
    except urllib.error.HTTPError as exc:
        body_text = exc.read(8192).decode("utf-8", "replace")
        raise DevinHTTPError(exc.code, body_text) from None
    uids: list[str] = []
    for field, wire, value in iter_fields(data):
        if field != 1 or wire != 2:
            continue
        for inner_field, inner_wire, inner_value in iter_fields(value):
            if inner_field == 22 and inner_wire == 2:
                uids.append(inner_value.decode("utf-8", "replace"))
    if not uids:
        raise DevinError("GetCliModelConfigs returned no models")
    return uids


def new_ids(seed: str) -> dict[str, str]:
    """Stable per-conversation upstream identifiers derived from a Freehand session id."""
    base = seed or str(uuid.uuid4())
    return {"session": str(uuid.uuid5(uuid.NAMESPACE_URL, "freehand-devin-session:" + base)),
            "cascade": str(uuid.uuid5(uuid.NAMESPACE_URL, "freehand-devin-cascade:" + base)),
            "trajectory": str(uuid.uuid5(uuid.NAMESPACE_URL, "freehand-devin-trajectory:" + base))}
