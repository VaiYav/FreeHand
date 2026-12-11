"""Offline tests for the devin-acp provider: text protocol, parsing, JSON-RPC plumbing against a fake server."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from freehand import session
from freehand.runtime import devinacp, devinconnect, providers


def agent(items=(), prompt="system prompt", **cfg):
    cfg = {"model": "swe-2-1-medium", "workdir": "/tmp/work", **cfg}
    return SimpleNamespace(cfg=cfg, prompt=prompt, items=list(items),
                           tools=[{"name": "bash", "description": "run a shell command",
                                   "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                   "required": ["command"]}}],
                           meta={"session_id": "sid"}, h="hash", _on_stream=lambda *a: None,
                           sending=lambda *a, **k: None)


# ---- text protocol ----

def test_serialize_includes_system_tools_and_transcript_in_order():
    items = [
        {"role": "user", "content": "fix the test"},
        {"role": "assistant", "content": "Looking.",
         "tool_calls": [{"id": "call_acp_0", "type": "function",
                         "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]},
        {"role": "tool", "tool_call_id": "call_acp_0", "content": "a.txt\n[exit 0]"},
    ]
    text = providers.DevinACP.serialize(agent(items))
    assert "<system>\nsystem prompt\n</system>" in text
    assert '"name": "bash"' in text and "tool_call" in text
    assert "[user]\nfix the test" in text
    assert "[assistant]\nLooking." in text
    assert '```tool_call\n{"name": "bash", "arguments": {"command": "ls"}}\n```' in text
    assert "[tool result]\na.txt\n[exit 0]" in text
    convo = text.split("<conversation>", 1)[1]
    assert convo.index("[user]") < convo.index("[assistant]") < convo.index("[tool result]")


def test_parse_output_extracts_valid_blocks_and_keeps_malformed_as_text():
    text = ('I will run it.\n```tool_call\n{"name": "bash", "arguments": {"command": "echo hi"}}\n```\n'
            'and a broken one\n```tool_call\n{not json}\n```')
    content, calls = providers.DevinACP.parse_output(text)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "bash"
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "echo hi"}
    assert "I will run it." in content and "{not json}" in content     # malformed stays visible
    assert '{"name": "bash"' not in content                             # valid block left the text


def test_parse_output_plain_text_has_no_calls():
    content, calls = providers.DevinACP.parse_output("just an answer")
    assert content == "just an answer" and calls == []


def test_parse_output_multiple_parallel_calls():
    text = ('```tool_call\n{"name": "bash", "arguments": {"command": "a"}}\n```\n'
            '```tool_call\n{"name": "bash", "arguments": {"command": "b"}}\n```')
    content, calls = providers.DevinACP.parse_output(text)
    assert len(calls) == 2 and content == ""
    assert [json.loads(c["function"]["arguments"])["command"] for c in calls] == ["a", "b"]


def test_an_answered_tool_call_does_not_hide_a_pending_call_from_a_later_response():
    text = '```tool_call\n{"name": "bash", "arguments": {"command": "echo fixture"}}\n```'
    provider = providers.DevinACP()
    _, first = provider.parse_output(text)
    _, second = provider.parse_output(text)
    items = [{"role": "assistant", "tool_calls": first},
             {"role": "tool", "tool_call_id": first[0]["id"], "content": "fixture"},
             {"role": "assistant", "tool_calls": second}]
    assert first[0]["id"] != second[0]["id"]
    assert provider.open_calls(items) == [second[0]["id"]]


# ---- JSON-RPC client against a fake devin-acp server ----

FAKE_SERVER = r'''
import json, os, sys
from pathlib import Path

def reply(msg, result):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\n")
    sys.stdout.flush()

sessions = 0
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method", "")
    if method == "initialize":
        reply(msg, {"protocolVersion": 1, "agentCapabilities": {"sessionCapabilities": {"delete": {}}}})
    elif method == "session/new":
        cwd = Path(msg["params"]["cwd"])
        assert cwd.resolve() == Path.cwd().resolve() and cwd.is_dir()
        config = json.loads((Path(os.environ["XDG_CONFIG_HOME"]) / "devin" / "config.json").read_text())
        assert {"read", "write", "exec", "mcp__*"} <= set(config["permissions"]["deny"])
        sessions += 1
        requested = sys.argv[-1]
        if requested.startswith("claude-opus-4-6"):
            options = [{"id": "model", "currentValue": requested}]
        else:
            model = "adaptive" if requested == "adaptive" else "swe-2-1-medium"
            options = [{"id": "model", "currentValue": model}, {"id": "thought_level", "currentValue": "medium"},
                       {"id": "speed", "currentValue": "standard"}]
        reply(msg, {"sessionId": "fake-%d" % sessions, "configOptions": options})
    elif method == "session/set_mode":
        assert msg["params"]["modeId"] == "ask"
        reply(msg, {})
    elif method == "session/set_config_option":
        choice = msg["params"]
        allowed = {"thought_level": "high", "speed": "ultrafast"}
        assert choice["value"] == allowed[choice["configId"]]
        reply(msg, {"configOptions": [{"id": choice["configId"], "currentValue": choice["value"]}]})
    elif method == "session/prompt":
        prompt = msg["params"]["prompt"][0]["text"]
        answer = "echo-of:" + prompt[-20:]
        for piece in (answer[:5], answer[5:]):
            note = {"jsonrpc": "2.0", "method": "session/update",
                    "params": {"sessionId": msg["params"]["sessionId"],
                               "update": {"sessionUpdate": "agent_message_chunk",
                                          "content": {"type": "text", "text": piece}}}}
            sys.stdout.write(json.dumps(note) + "\n")
        sys.stdout.flush()
        reply(msg, {"stopReason": "end_turn",
                    "usage": {"inputTokens": 100, "outputTokens": 10, "cachedReadTokens": 80, "cachedWriteTokens": 5}})
    elif method == "session/delete":
        reply(msg, {})
    elif "id" in msg:
        reply(msg, {})
'''


def write_fake(tmp_path, server_code):
    server = tmp_path / "fake_acp_server.py"
    server.write_text(server_code, encoding="utf-8")
    fake = tmp_path / "devin"
    fake.write_text(f"#!/bin/sh\nexec {sys.executable} {server} \"$@\"\n", encoding="utf-8")
    fake.chmod(0o755)
    return fake


@pytest.fixture()
def fake_devin(monkeypatch, tmp_path):
    fake = write_fake(tmp_path, FAKE_SERVER)
    monkeypatch.setattr(devinacp, "devin_binary", lambda: str(fake))
    return fake


def test_acp_client_full_roundtrip(fake_devin):
    client = devinacp.DevinACPClient(model="swe-2-1-medium", timeout=30)
    try:
        sid = client.new_session(effort="high", speed="ultrafast")
        assert sid == "fake-1"
        seen = []
        result = client.prompt(sid, "x" * 40, on_chunk=seen.append)
        assert result["text"] == "".join(seen)
        assert result["text"].startswith("echo-of:")
        assert result["stop_reason"] == "end_turn"
        assert result["usage"] == {"prompt": 100, "completion": 10, "cached": 80, "cache_create": 5}
        client.delete_session(sid)
    finally:
        client.close()
    assert client.proc.poll() is not None
    with pytest.raises(devinacp.ACPError, match="unexpected model"):
        with_fake = devinacp.DevinACPClient(timeout=30)
        try:
            with_fake.new_session(accept_model=lambda current: current == "wrong-family")
        finally:
            with_fake.close()


def test_acp_client_permission_requests_are_rejected(tmp_path, monkeypatch):
    server = r'''
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method", "")
    if method == "initialize":
        out = {"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": 1}}
    elif method == "session/new":
        out = {"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "s1"}}
    elif method == "session/prompt":
        # server asks the client for permission, expects a response, then finishes
        ask = {"jsonrpc": "2.0", "id": 9001, "method": "session/request_permission",
               "params": {"options": [{"kind": "allow_once", "optionId": "allow"},
                                      {"kind": "reject_once", "optionId": "reject"}]}}
        sys.stdout.write(json.dumps(ask) + "\n")
        sys.stdout.flush()
        for answer in sys.stdin:            # wait for the client's answer to id 9001
            got = json.loads(answer)
            if got.get("id") == 9001:
                assert got["result"]["outcome"] == {"outcome": "selected", "optionId": "reject"}
                break
        out = {"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn", "usage": {}}}
    elif method == "session/set_mode":
        out = {"jsonrpc": "2.0", "id": msg["id"], "result": {}}
    else:
        continue
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
'''
    fake = write_fake(tmp_path, server)
    monkeypatch.setattr(devinacp, "devin_binary", lambda: str(fake))
    client = devinacp.DevinACPClient(timeout=30)
    try:
        sid = client.new_session()
        result = client.prompt(sid, "hi")
        assert result["stop_reason"] == "end_turn"
    finally:
        client.close()


def test_send_uses_parsed_tool_calls_and_usage(fake_devin, monkeypatch):
    server_answer = '```tool_call\n{"name": "bash", "arguments": {"command": "echo hi"}}\n```'

    def fake_prompt(self, session_id, text, on_chunk=None):
        for piece in (server_answer[:10], server_answer[10:]):
            if on_chunk:
                on_chunk(piece)
        return {"text": server_answer, "reasoning": "thoughts", "stop_reason": "end_turn",
                "usage": {"prompt": 100, "completion": 10, "cached": 80, "cache_create": 5}}

    monkeypatch.setattr(devinacp.DevinACPClient, "prompt", fake_prompt)
    monkeypatch.setattr(devinacp.DevinACPClient, "new_session", lambda self, **options: "s1")
    monkeypatch.setattr(devinacp.DevinACPClient, "delete_session", lambda self, sid: None)
    p = providers.DevinACP()
    result = p.send(agent(), None, "")
    assert result["output"]["tool_calls"][0]["function"]["name"] == "bash"
    assert json.loads(result["output"]["tool_calls"][0]["function"]["arguments"]) == {"command": "echo hi"}
    assert result["output"]["reasoning_content"] == "thoughts"
    assert result["usage"]["input_tokens"] == 100
    assert result["usage"]["input_tokens_details"]["cached_tokens"] == 80
    p.close()


@pytest.mark.parametrize(("requested", "selected"), [("swe-2-1-high", "swe-2-1-high"), ("auto", "adaptive")])
def test_send_verifies_the_expected_model_family(fake_devin, requested, selected):
    p = providers.DevinACP()
    try:
        assert p.send(agent(model=requested), None, "")["model"] == selected
    finally:
        p.close()


def test_send_rejects_an_unknown_model_instead_of_prompting_the_cli_default(fake_devin, monkeypatch):
    def reject_prompt(*args, **kwargs):
        pytest.fail("the CLI fallback must not receive the prompt")

    monkeypatch.setattr(devinacp.DevinACPClient, "prompt", reject_prompt)
    p = providers.DevinACP()
    try:
        with pytest.raises(providers.HTTPStatusError) as caught:
            p.send(agent(model="unknown-model"), None, "")
        assert "unexpected model: swe-2-1-medium" in caught.value.body
    finally:
        p.close()


def test_parse_output_accepts_a_complete_block_without_closing_fence():
    text = 'running it\n```tool_call\n{"name": "bash", "arguments": {"command": "echo hi\\nthere"}}'
    content, calls = providers.DevinACP.parse_output(text)
    assert len(calls) == 1
    assert json.loads(calls[0]["function"]["arguments"])["command"] == "echo hi\nthere"
    assert "tool_call" not in content and content == "running it"


def test_parse_output_leaves_truncated_json_literal():
    text = '```tool_call\n{"name": "bash", "arguments": {"command": "echo'
    content, calls = providers.DevinACP.parse_output(text)
    assert calls == [] and "```tool_call" in content


def test_parse_output_two_blocks_one_unclosed():
    text = ('```tool_call\n{"name": "bash", "arguments": {"command": "a"}}\n```\n'
            'then\n```tool_call\n{"name": "bash", "arguments": {"command": "b"}}')
    content, calls = providers.DevinACP.parse_output(text)
    assert len(calls) == 2
    assert "then" in content and "tool_call" not in content


def test_parse_output_leaves_nondictionary_arguments_as_text():
    text = 'sample:\n```tool_call\n{"name": "bash", "arguments": "echo hi"}\n```'
    assert providers.DevinACP.parse_output(text) == (text, [])


def test_devin_variants_route_only_supported_combinations():
    variants = ["swe-2-1-medium", "swe-2-1-high", "swe-2-1-high-lightning", "swe-2-1-max-lightning",
                "gpt-6-2-astra-high", "gpt-6-2-astra-high-priority", "swe-1-6-fast"]
    cfg = {"model": "swe-2-1-high-lightning", "reasoning_effort": "low", "devin_models": variants}
    assert providers.DevinChat.selected_variant(cfg) == "swe-2-1-high-lightning"
    assert providers.DevinChat.selected_variant({**cfg, "speed": "standard"}) == "swe-2-1-high"
    assert providers.DevinChat.selected_variant({**cfg, "devin_effort": "max"}) == "swe-2-1-max-lightning"
    assert providers.DevinChat.efforts("swe-2-1-high", variants) == ["medium", "high", "max"]
    assert providers.DevinChat.speeds("swe-2-1-high", variants) == ["standard", "ultrafast"]
    assert providers.DevinChat.speeds("swe-2-1-high", variants, effort="medium") == []
    assert providers.DevinChat.speeds("gpt-6-2-astra-high", variants) == ["standard", "fast"]
    assert providers.DevinChat.speeds("swe-1-6-fast", variants) == []
    with pytest.raises(providers.HTTPStatusError):
        providers.DevinChat.selected_variant({**cfg, "speed": "fast"})


def test_model_catalog_collapses_settings_but_preserves_distinct_models():
    fusion_fast = "fusion-claude-opus-5-5-medium-fast-sidekick-swe-2-medium"
    fusion_standard = "fusion-claude-opus-5-5-medium-sidekick-swe-2-medium"
    catalog = ["swe-2-1-medium", "swe-2-1-lightning", "swe-2-1-high-lightning", "swe-2-flash-high",
               "nemotron-3-5-lightning-none", "nemotron-3-5-lightning-high", "glm-5-2", "glm-5-2-max-1m",
               "glm-5-2-1m", "claude-opus-4-6-thinking", "claude-opus-4-6", fusion_fast, fusion_standard]
    cfg = {"provider": providers.DEVIN_ACP, "devin_models": catalog}
    assert session.catalog_models(cfg, catalog) == [
        "swe-2-1", "swe-2-flash", "nemotron-3-5-lightning", "glm-5-2", "glm-5-2-1m", "claude-opus-4-6", "fusion",
    ]
    assert session.catalog_model(cfg, "auto") == "adaptive"
    assert session.catalog_models({"provider": providers.RESPONSES}, catalog) == catalog
    assert providers.DevinChat.selected_variant({**cfg, "model": "fusion"}) == fusion_standard
    assert providers.DevinChat.selected_variant({**cfg, "model": fusion_fast}) == fusion_fast
    assert session.model_variants({**cfg, "model": "fusion"}) is None


def test_cold_family_pick_starts_standard_and_commands_pick_exact_variants(tmp_path, monkeypatch):
    models = ["fixture-high-fast", "fixture-high", "fixture-low", "fixture-low-fast"]
    monkeypatch.setenv("DEVIN_API_KEY", "fixture")
    monkeypatch.setattr(devinconnect, "fetch_model_uids", lambda *args, **kwargs: models)
    cfg = session.new_config(tmp_path, interactive=True, overrides={"model": "devin:fixture"})
    assert cfg["model"] == "fixture" and cfg["devin_models"] == models
    assert providers.DevinChat.selected_variant(cfg) == "fixture-high"
    assert session.current_effort(cfg) == "high" and session.current_speed(cfg) == "standard"
    assert session.model_efforts(cfg) == ["low", "high"]
    assert session.model_speeds(cfg) == ["standard", "fast"]
    cfg.update(session.option_changes(cfg, effort="low"))
    assert providers.DevinChat.selected_variant(cfg) == "fixture-low"
    cfg.update(session.option_changes(cfg, speed="fast"))
    assert providers.DevinChat.selected_variant(cfg) == "fixture-low-fast"
    assert session.current_effort(cfg) == "low" and session.current_speed(cfg) == "fast"
    session.write_settings({"provider": providers.DEVIN, "model": "fixture"})
    assert providers.DevinChat.selected_variant(session.new_config(tmp_path, interactive=True)) == "fixture-high"


def test_acp_thinking_option_uses_and_verifies_legacy_selector(fake_devin):
    catalog = ["claude-opus-4-6", "claude-opus-4-6-thinking"]
    cfg = {"model": catalog[0], "provider": providers.DEVIN_ACP, "devin_models": catalog}
    assert session.model_efforts(cfg) == ["none", "high"]
    cfg.update(session.option_changes(cfg, effort="high"))
    p = providers.DevinACP()
    try:
        assert p.send(agent(**cfg), None, "")["model"] == catalog[1]
    finally:
        p.close()


def test_custom_devin_connect_endpoint_does_not_get_cli_key(monkeypatch):
    def reject_cli_lookup():
        pytest.fail("the CLI key belongs to Devin's standard endpoint")

    monkeypatch.setattr(providers._devinconnect, "load_api_key", reject_cli_lookup)
    with pytest.raises(providers.HTTPStatusError):
        providers.DevinChat().send(agent(api_base="https://custom.example"), None, "")


def test_devin_credentials_follow_cli_data_home_and_exact_field(tmp_path, monkeypatch):
    for key in ("DEVIN_API_KEY", "DEVIN_CREDENTIALS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    data = tmp_path / "devin"
    data.mkdir()
    (data / "credentials.toml").write_text('windsurf_api_key_unused = "other"\nwindsurf_api_key = "fixture"\n')
    assert providers._devinconnect.load_api_key() == "fixture"
