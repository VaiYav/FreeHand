"""Offline tests for the Devin Connect-RPC provider."""
from __future__ import annotations

from types import SimpleNamespace

from freehand import session
from freehand.runtime import devinconnect, providers


def agent(items=(), **cfg):
    cfg = {"model": "swe-2.1", "reasoning_effort": "high", "max_output_tokens": 128, **cfg}
    return SimpleNamespace(cfg=cfg, prompt="system prompt", items=list(items), tools=[], meta={"session_id": "sid"},
                           h="hash", _on_stream=lambda *args: None)


def test_devin_selector_maps_model_family_and_effort():
    assert providers.DevinChat.selector("swe-2.1", "high") == "swe-2-1-high"
    assert providers.DevinChat.selector("swe-2-1-xhigh", "low") == "swe-2-1-xhigh"
    assert providers.DevinChat.selector("swe-2", "low") == "swe-2-medium"
    assert providers.DevinChat.selector("claude-opus-5-5-medium", "high") == "claude-opus-5-5-medium"


def test_devin_payload_preserves_signed_thinking_and_chat_shape():
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}
    items = [
        {"role": "user", "content": [{"type": "input_text", "text": "look"}, img]},
        {"role": "assistant", "content": "Checking.", "reasoning_content": "all reasoning",
         "devin_thinking": {"text": "signed block", "signature": "sig", "signature_type": "type",
                            "selector": "swe-2-1-high"},
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "bash", "arguments": '{"command":"ls"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        {"role": "user", "content": "note one"},
        {"role": "user", "content": "note two"},
    ]
    payload = providers.DevinChat().payload(agent(items))
    assert payload["system"] == "system prompt"
    assert payload["selector"] == "swe-2-1-high" and payload["max_tokens"] == 128
    assert payload["messages"][0]["source"] == 1 and payload["messages"][0]["text"] == "look"
    assert payload["messages"][0]["images"] == [("QQ==", "image/png")]
    assistant = payload["messages"][1]
    assert assistant["source"] == 2
    assert assistant["tool_calls"] == [{"id": "call_1", "name": "bash", "args": '{"command":"ls"}'}]
    assert assistant["thinking"]["signature"] == "sig" and assistant["thinking"]["signature_type"] == "type"
    assert payload["messages"][2]["source"] == 4 and payload["messages"][2]["tool_call_id"] == "call_1"
    assert payload["messages"][3]["text"] == "note one\n\nnote two"


def test_devin_send_assembles_text_reasoning_tool_calls_and_usage(monkeypatch):
    sent = {}

    def fake_stream(key, payload, ids, host=None, timeout=0):
        sent.update({"key": key, "payload": payload, "ids": ids, "host": host})
        yield {"kind": "reasoning", "text": "think"}
        yield {"kind": "signature", "signature": "sig", "signature_type": "sigtype"}
        yield {"kind": "text", "text": "run "}
        yield {"kind": "text", "text": "bash"}
        yield {"kind": "tool_call", "call": {"id": "call_1", "name": "bash", "args": '{"command":'}}
        yield {"kind": "tool_call", "call": {"args": '"ls"}'}}
        yield {"kind": "finish", "finish": "tool_calls"}
        yield {"kind": "usage", "usage": {"prompt": 10, "completion": 4, "cache_create": 2, "cached": 3}}

    monkeypatch.setattr(providers._devinconnect, "stream_chat", fake_stream)
    streams = []
    a = agent([], api_base="https://server.codeium.com")
    a._on_stream = lambda kind, data: streams.append((kind, data))
    result = providers.DevinChat().send(a, "token", "api_key")
    assert sent["key"] == "token" and sent["payload"]["selector"] == "swe-2-1-high"
    out = result["output"]
    assert out["content"] == "run bash" and out["reasoning_content"] == "think"
    assert out["devin_thinking"] == {"text": "think", "signature": "sig", "signature_type": "sigtype",
                                     "selector": "swe-2-1-high"}
    assert out["tool_calls"][0]["function"]["arguments"] == '{"command":"ls"}'
    assert result["usage"]["input_tokens"] == 10 and result["usage"]["input_tokens_details"]["cached_tokens"] == 3
    assert result["usage"]["output_tokens"] == 4
    assert ("response.output_text.delta", {"delta": "run "}) in streams


def test_devin_strip_reasoning_removes_the_vendor_signature_too():
    items = [{"role": "assistant", "content": "x", "reasoning_content": "r", "devin_thinking": {"signature": "s"}}]
    assert providers.DevinChat().strip_reasoning(items) == 2
    assert "reasoning_content" not in items[0] and "devin_thinking" not in items[0]


def test_devinconnect_protobuf_round_trip_and_frame_decoding():
    encoded = devinconnect.sfield(3, "hello") + devinconnect.vfield(5, 10)
    fields = devinconnect.iter_fields(encoded)
    assert fields == [(3, 2, b"hello"), (5, 0, 10)]
    frame = (devinconnect.sfield(3, "hi") + devinconnect.sfield(9, "why") + devinconnect.sfield(10, "sig") +
             devinconnect.vfield(5, 10))
    events = devinconnect.decode_chat_frame(frame)
    assert events[0] == {"kind": "text", "text": "hi"}
    assert events[1] == {"kind": "reasoning", "text": "why"}
    assert events[-2] == {"kind": "finish", "finish": "tool_calls"}
    assert events[-1] == {"kind": "signature", "signature": "sig", "signature_type": ""}


def test_devinconnect_reads_the_cli_credential_file_without_printing_it(tmp_path, monkeypatch):
    monkeypatch.delenv("DEVIN_API_KEY", raising=False)
    path = tmp_path / "credentials.toml"
    path.write_text('windsurf_api_key = "test-session-token"\n', encoding="utf-8")
    monkeypatch.setenv("DEVIN_CREDENTIALS", str(path))
    assert devinconnect.load_api_key() == "test-session-token"


def test_devin_is_a_builtin_service_with_a_safe_default():
    spec = session.SERVICES["devin"]
    assert spec["provider"] == providers.DEVIN and spec["api_key_env"] == "DEVIN_API_KEY"
    assert spec["model"] == "swe-2-1-medium"
    assert session.DEFAULT_MODELS[providers.DEVIN] == "swe-2-1-medium"
    assert providers.DEVIN in providers.PROVIDERS
    assert providers.FORMAT_NAMES[providers.DEVIN] == "Devin Connect"


def test_models_command_uses_the_devin_cli_credential(monkeypatch, capsys):
    from freehand import cli
    calls = {}
    monkeypatch.setattr(session, "load_settings", lambda: {})
    monkeypatch.setattr(providers, "api_key", lambda env: None)
    monkeypatch.setattr(providers._devinconnect, "load_api_key", lambda: "cli-token")
    def refresh(key, base, provider, timeout=60):
        calls["call"] = (key, base, provider)
        return [{"slug": "swe-2-1-medium"}]
    monkeypatch.setattr(session, "refresh_models", refresh)
    args = SimpleNamespace(provider=providers.DEVIN, sync=False, catalog_url=None)
    assert cli.cmd_models(args) == 0
    assert calls["call"] == ("cli-token", providers.DevinChat.api_base, providers.DEVIN)
    assert "swe-2-1-medium" in capsys.readouterr().out


def test_login_devin_reuses_the_cli_credential_without_copying_it(tmp_path, monkeypatch, capsys):
    from freehand import cli
    monkeypatch.setattr(providers._devinconnect, "load_api_key", lambda: "cli-token")
    args = SimpleNamespace(service="devin", key_env=None, default=True)
    assert cli.cmd_login(args) == 0
    out = capsys.readouterr().out
    assert "nothing was copied" in out and "Provider of new sessions: devin" in out
    settings = session.load_settings()
    assert settings["provider"] == providers.DEVIN and settings["model"] == "swe-2-1-medium"
    assert not session.auth.Store().api_keys().get("DEVIN_API_KEY")
