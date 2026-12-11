"""Offline tests for the Devin Connect-RPC provider."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from freehand import session
from freehand.runtime import auth, devinconnect, providers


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
    img = {"type": "input_image", "image_url": "data:image/png;base64,QQ=="}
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
        return [{"slug": model} for model in ("swe-2-1-medium", "swe-2-1-high", "swe-2-1-medium-lightning")]
    monkeypatch.setattr(session, "refresh_models", refresh)
    args = SimpleNamespace(provider=providers.DEVIN, sync=False, catalog_url=None)
    assert cli.cmd_models(args) == 0
    assert calls["call"] == ("cli-token", providers.DevinChat.api_base, providers.DEVIN)
    assert capsys.readouterr().out.splitlines() == ["swe-2-1"]


def test_models_command_respects_devin_auth_none(monkeypatch, capsys):
    from freehand import cli
    session.write_settings({"provider": providers.DEVIN, "auth": "none"})
    monkeypatch.setattr(devinconnect, "load_api_key", lambda: pytest.fail("must not read the CLI credential"))
    monkeypatch.setattr(devinconnect, "fetch_model_uids", lambda *a, **k: pytest.fail("must not contact the service"))
    assert cli.main(["models", "--provider", "devin"]) == 1
    assert "Devin model discovery requires" in capsys.readouterr().err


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


def test_models_all_groups_every_ready_provider_and_marks_the_home_one(monkeypatch, capsys):
    from freehand import cli
    monkeypatch.setattr(providers, "api_key", lambda env: None)
    monkeypatch.setattr(providers._devinconnect, "load_api_key", lambda: "cli-token")
    monkeypatch.setattr(providers._devinacp, "devin_binary", lambda: None)
    monkeypatch.setattr(auth.Store, "has_login", lambda self: True)
    monkeypatch.setattr(auth.Store, "access_token", lambda self: "fixture-only")
    monkeypatch.setattr(session, "refresh_models", lambda *a, **k: [{"slug": "shared"}])
    assert cli.main(["models", "--all"]) == 0
    out = capsys.readouterr().out
    assert "devin · Devin · provider of new sessions" in out
    assert "devin-acp" not in out
    assert "  openai-responses:shared\n" in out and "  devin:shared\n" in out


def test_models_all_hides_a_broken_provider_behind_its_section(monkeypatch, capsys):
    from freehand import cli
    monkeypatch.setattr(providers, "api_key", lambda env: None)
    monkeypatch.setattr(providers._devinconnect, "load_api_key", lambda: "cli-token")
    monkeypatch.setattr(providers._devinacp, "devin_binary", lambda: None)
    monkeypatch.setattr(auth.Store, "has_login", lambda self: True)
    monkeypatch.setattr(auth.Store, "access_token", lambda self: "fixture-only")

    def refresh(key, base, provider=providers.RESPONSES, **kwargs):
        if provider == providers.DEVIN:
            raise RuntimeError("fixture outage")
        return [{"slug": "fixture-model"}]

    monkeypatch.setattr(session, "refresh_models", refresh)
    assert cli.main(["models", "--all"]) == 1
    output = capsys.readouterr()
    assert "openai-responses:fixture-model" in output.out
    assert "Could not list models" in output.err and "fixture outage" not in output.err


def test_cli_provider_model_effort_and_speed_reach_the_wire(tmp_path, monkeypatch, capsys):
    from fakes import FakeResponses, say
    from freehand import cli
    server = FakeResponses([[say("response")]])
    try:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(providers.Responses, "api_base", server.url + "/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
        assert cli.main(["--model", "openai-responses:gpt-6.2-sol", "--speed", "ultrafast", "--effort", "low",
                         "-p", "hello"]) == 0
        assert server.requests[0]["model"] == "gpt-6.2-sol"
        assert server.requests[0]["service_tier"] == "ultrafast"
        assert server.requests[0]["reasoning"]["effort"] == "low"
        assert cli.main(["--model", "openai-responses:fixture-model", "--speed", "fast", "-p", "hello"]) == 2
        assert "speed of fixture-model cannot be set" in capsys.readouterr().err
        assert cli.main(["--provider", "anthropic", "--model", "openai-responses:gpt-6.2-sol", "-p", "hello"]) == 2
        assert len(server.requests) == 1
    finally:
        server.close()


def test_cli_resume_with_qualified_model_switches_and_persists_the_route(tmp_path, monkeypatch):
    from fake_providers import FakeAnthropic, text
    from fakes import FakeResponses, say
    from freehand import cli
    first = FakeResponses([[say("first reply")]])
    second = FakeAnthropic([[text("second reply")], [text("third reply")]])
    try:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "default-fixture")
        monkeypatch.setenv("CLAUDE_FIXTURE_KEY", "connection-fixture")
        session.write_settings({"api_base": first.url, "model": "shared", "connections": {"claude": {
            "name": "Second provider", "config": {"provider": providers.ANTHROPIC, "api_base": second.url,
                                                  "api_key_env": "CLAUDE_FIXTURE_KEY"},
        }}})
        before = session.settings_path().read_bytes()
        assert cli.main(["-p", "first message"]) == 0
        directory = session.for_cwd(tmp_path, interactive_only=False)[0]["path"]
        assert cli.main(["--resume", directory.name, "--model", "connection/claude:shared",
                         "-p", "second message"]) == 0
        assert cli.main(["--resume", directory.name, "-p", "third message"]) == 0
        assert len(first.requests) == 1 and len(second.requests) == 2
        assert all(req["model"] == "shared" for req in second.requests)
        assert all(headers["x-api-key"] == "connection-fixture" for headers in second.headers)
        assert "first reply" in json.dumps(second.requests[0]["messages"])
        cfg = json.loads((directory / "config.json").read_text())
        assert cfg["provider"] == providers.ANTHROPIC and cfg["connection_id"] == "claude"
        assert session.settings_path().read_bytes() == before
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("resume", [False, True])
def test_cli_devin_combines_effort_and_speed_from_a_cold_catalog(tmp_path, monkeypatch, resume):
    from freehand import cli
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEVIN_API_KEY", "fixture-only")
    discovery, selectors = [], []

    def catalog(key, **kwargs):
        discovery.append(key)
        return ["fixture-medium", "fixture-high-fast", "fixture-high-lightning"]

    def reply(key, payload, *args, **kwargs):
        selectors.append(payload["selector"])
        yield {"kind": "text", "text": "fixture reply"}

    monkeypatch.setattr(devinconnect, "fetch_model_uids", catalog)
    monkeypatch.setattr(devinconnect, "stream_chat", reply)
    model = ["--model", "devin:fixture"]
    if resume:
        assert cli.main(["--model", "devin:fixture-medium", "-p", "first message"]) == 0
        assert selectors == ["fixture-medium"] and not discovery
        model = ["--continue"]
    assert cli.main([*model, "--effort", "high", "--speed", "fast", "-p", "hello"]) == 0
    assert selectors[-1] == "fixture-high-fast" and discovery == ["fixture-only"]


def test_terminal_background_catalog_refresh_does_not_use_chatgpt_signin_on_other_routes(monkeypatch):
    from freehand import ui
    queued = []
    monkeypatch.setattr(ui.threading, "Thread", lambda **kwargs: queued.append(kwargs))
    terminal = object.__new__(ui.Interactive)
    terminal.agent = SimpleNamespace(cfg={"provider": providers.DEVIN, "api_base": providers.DevinChat.api_base})
    terminal.refresh_models_later()
    terminal.agent.cfg = {"provider": providers.RESPONSES, "api_base": "https://example.invalid/v1", "auth": "chatgpt"}
    terminal.refresh_models_later()
    assert not queued


def test_terminal_picker_switches_same_named_models_and_validates_speed(tmp_path, monkeypatch):
    from repl_driver import Driver, wait_until
    model = "gpt-6.2-sol"
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-only")
    session.write_settings({"model": model, "active_connection": "current", "connections": {
        "current": {"name": "First provider", "config": {"model": model}, "models": [model]},
        "second": {"name": "Second provider", "config": {"provider": providers.ANTHROPIC, "model": model},
                   "models": [model]},
    }})
    directory = session.create(tmp_path, interactive=True)
    drv = Driver(directory, tmp_path)
    try:
        drv.send("/speed fast\r")
        wait_until(lambda: "Speed: fast" in drv.out, what="speed selection")
        assert drv.app.agent.cfg["service_tier"] == "fast"
        drv.wait_idle()
        drv.send("/model\r")
        wait_until(lambda: drv.app.asking == "Model", what="provider model picker")
        drv.send("\x1b[B\r")
        wait_until(lambda: "(connection/second)" in drv.out, what="other provider with the same model ID")
        assert drv.app.agent.cfg["provider"] == providers.ANTHROPIC
        assert not drv.app.agent.cfg.get("service_tier")
        assert session.load_settings()["active_connection"] == "current"
        drv.wait_idle()
        drv.send("/speed ultrafast\r")
        wait_until(lambda: "cannot be set" in drv.out, what="unsupported speed is rejected")
        drv.wait_idle()
        drv.send("/effort medium\r")
        wait_until(lambda: "Reasoning effort: medium" in drv.out, what="new provider effort")
        assert json.loads((directory / "config.json").read_text())["reasoning_effort"] == "medium"
    finally:
        drv.quit()
