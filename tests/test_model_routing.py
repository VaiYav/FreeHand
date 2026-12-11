"""Model selections are scoped to a conversation and reach the selected API."""
import json

from fake_providers import FakeAnthropic, FakeChat, text
from fakes import FakeResponses, say
import test_workbench as wb
from test_connections import add
from freehand import session, ui
from freehand.runtime import auth, providers

client = wb.client


def test_switch_keeps_history_and_other_conversations_on_their_own_provider(client):
    a = FakeResponses([[say("first reply")], [say("parallel reply")]])
    b = FakeChat([{"content": "switched reply"}])
    try:
        primary = add(client, "Responses", {"provider": providers.RESPONSES, "model": "shared",
                                           "api_base": a.url, "auth": "api_key"}, key="key-a", default=True)
        other = add(client, "Chat", {"provider": providers.CHAT, "model": "shared",
                                     "api_base": b.url, "auth": "api_key"}, key="key-b")
        first = client.hub.controller(wb.create(client, no_project=True))
        second = client.hub.controller(wb.create(client, no_project=True))
        first.send("before switching")
        first.worker.join(timeout=10)
        assert not first.busy
        url = f"/api/sessions/{first.dir.name}/config"
        assert client.request(url, {"key": "model", "value": f"connection/{other}:shared"})[0] == 200
        first.send("after switching")
        second.send("stay here")
        for controller in (first, second):
            controller.worker.join(timeout=10)
            assert not controller.busy
        assert [r["model"] for r in a.requests] == ["shared", "shared"]
        assert [r["model"] for r in b.requests] == ["shared"]
        assert a.headers[1]["Authorization"] == "Bearer key-a"
        assert b.headers[0]["authorization"] == "Bearer key-b"
        history = json.dumps(b.requests[0]["messages"])
        assert "before switching" in history and "first reply" in history and "after switching" in history
        assert "enc0" not in history
        assert session.load_settings()["active_connection"] == primary
        assert json.loads((first.dir / "config.json").read_text())["provider"] == providers.CHAT
        assert second.agent.cfg["provider"] == providers.RESPONSES
    finally:
        a.close()
        b.close()


def test_draft_model_effort_and_speed_are_applied_before_first_request(client, monkeypatch):
    # Keep the native Anthropic feature check while routing its SDK to the scripted local service.
    server = FakeAnthropic([[text("ready")]])
    anthropic_client = providers.anthropic_client
    monkeypatch.setattr(providers, "anthropic_client",
                        lambda token, _base, **options: anthropic_client(token, server.url, **options))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-key")
    original = session.load_settings()
    try:
        choice = {"model": "anthropic:claude-opus-5-5", "reasoning_effort": "low"}
        assert client.request("/api/sessions", {**choice, "speed": "ultrafast"})[0] == 400
        assert not list(session.sessions_dir().glob("*/config.json"))
        status, created = client.request("/api/sessions", {**choice, "speed": "fast"})
        assert status == 200, created
        controller = client.hub.controller(created["id"])
        assert controller.state()["speeds"] == ["standard", "fast"]
        controller.send("hello")
        controller.worker.join(timeout=30)
        assert not controller.busy
        assert server.requests[0]["model"] == "claude-opus-5-5"
        assert server.requests[0]["output_config"]["effort"] == "low"
        assert server.requests[0]["speed"] == "fast"
        assert session.load_settings() == original
    finally:
        server.close()


def test_pending_model_options_follow_the_selected_provider(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-other")
    original = session.load_settings()
    controller = client.hub.controller(wb.create(client))
    controller.busy = True
    controller.configure("model", "anthropic:claude-opus-5-5")
    controller.configure("reasoning_effort", "low")
    controller.configure("speed", "fast")
    assert controller.agent.provider.name == providers.RESPONSES
    assert controller.state()["speeds"] == ["standard", "fast"]
    controller.busy = False
    assert controller.apply_pending() is None
    assert controller.agent.provider.name == providers.ANTHROPIC
    assert controller.state()["reasoning_effort"] == "low"
    assert controller.state()["speed"] == "fast"
    controller.configure("model", "openai-responses:gpt-6.1-sol")
    controller.configure("speed", "ultrafast")
    cfg = controller.agent.cfg
    assert cfg["service_tier"] == "ultrafast" and cfg["api_key_env"] == "OPENAI_API_KEY"
    assert session.load_settings() == original


def test_native_provider_is_available_alongside_flat_custom_endpoint(client, monkeypatch):
    session.save_setting("api_base", "https://proxy.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    cfg = session.new_config(client.hub.cwd, interactive=True)
    assert session.model_source(cfg) == "connection/current"
    assert {s["source"] for s in ui.model_sources(cfg)} == {"connection/current", "openai-responses"}
    assert session.source_config(cfg, providers.RESPONSES)["api_base"] == providers.Responses.api_base
    assert cfg["api_key_env"] is None


def test_terminal_provider_inventory_uses_local_auth_and_canonical_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    auth.Store().set_api_key("ANTHROPIC_API_KEY", "fixture-key")
    auth.Store().set_api_key("TEAM_ROUTER_KEY", "fixture-key")
    router = {"provider": providers.CHAT, "api_base": session.SERVICES["openrouter"]["api_base"],
              "auth": "api_key", "api_key_env": "TEAM_ROUTER_KEY"}
    session.write_settings({"provider": providers.RESPONSES, "auth": "chatgpt", "connections": {
        "work": {"name": "Team router", "config": router},
        "another": {"name": "Another router", "config": router},
        "local": {"name": "Local server", "config": {"provider": providers.CHAT, "auth": "none",
                                                    "api_base": "http://localhost:9000/v1"}},
        "unsigned": {"name": "Unsigned Gemini", "config": {"provider": providers.CHAT, "auth": "api_key",
                     "api_base": session.SERVICES["gemini"]["api_base"]}},
    }})
    cfg = session.new_config(tmp_path, interactive=True)
    session.save_setting("gateway", {"api_base": "http://localhost:4000/v1"})

    def no_discovery(*_args, **_kwargs):
        raise AssertionError("Startup provider inventory must use local configuration only.")

    monkeypatch.setattr(ui, "_fetch_models", no_discovery)
    monkeypatch.setattr(session, "refresh_models", no_discovery)
    assert ui.available_provider_ids(cfg) == ["anthropic", "gateway", "openai", "openai-chat", "openrouter"]


def test_terminal_provider_inventory_requires_devin_cli_credential(tmp_path, monkeypatch):
    cfg = session.new_config(tmp_path, interactive=True)
    monkeypatch.setattr("freehand.runtime.devinacp.devin_binary", lambda: "devin")
    assert ui.available_provider_ids(cfg) == []

    auth.Store().set_api_key("DEVIN_API_KEY", "fixture-key")
    assert ui.available_provider_ids(cfg) == ["devin"]

    monkeypatch.setenv("DEVIN_API_KEY", "fixture-key")
    assert ui.available_provider_ids(cfg) == ["devin", "devin-acp"]


def test_pending_devin_effort_and_speed_apply_as_a_pair(client):
    model = "swe-2-1-medium"
    session.write_settings({"provider": providers.DEVIN_ACP, "model": model})
    session._atomic_write_json(auth.home() / "models.json", {
        "devin_catalogs": {providers.DEVIN_ACP: [model, f"{model}-fast", "swe-2-1-high-fast"]},
    })
    controller = client.hub.controller(wb.create(client, no_project=True))
    controller.busy = True
    controller.configure("speed", "fast")
    controller.configure("reasoning_effort", "high")
    controller.busy = False
    assert controller.apply_pending() is None
    assert providers.DevinChat.selected_variant(controller.agent.cfg) == "swe-2-1-high-fast"


def test_catalog_collapses_devin_variants_and_preserves_a_legacy_sessions_model(client, monkeypatch):
    legacy = "swe-2-1-high-lightning"
    raw = [legacy, "swe-2-1-medium", "swe-2-1-high", "swe-2-flash-medium"]
    session.save_setting("provider", providers.DEVIN_ACP)
    session.save_setting("model", legacy)
    session._atomic_write_json(auth.home() / "models.json", {"devin_catalogs": {providers.DEVIN_ACP: raw}})
    monkeypatch.setattr(ui, "models_now", lambda cfg: raw)

    sid = wb.create(client, no_project=True)
    state = client.request(f"/api/sessions/{sid}")[1]["state"]
    assert (state["provider_id"], state["model_family"], state["model"]) == (providers.DEVIN_ACP, "swe-2-1", legacy)
    assert state["reasoning_effort"] == "high" and state["speed"] == "ultrafast"
    status, catalog = client.request(f"/api/sessions/{sid}/models")
    assert status == 200 and catalog["models"] == ["swe-2-1", "swe-2-flash"]
    assert catalog["current"] == "swe-2-1" and catalog["model_families"][legacy] == "swe-2-1"
    assert "ultrafast" in catalog["variants"]["swe-2-1"]["options"]["high"]


def test_saved_connection_label_does_not_replace_the_actual_provider_id(client, monkeypatch):
    model = "acme/model-fast"
    cid = add(client, "Team account", {"provider": providers.CHAT, "model": model,
                                      "api_base": session.SERVICES["openrouter"]["api_base"], "auth": "none"},
              default=True)
    monkeypatch.setattr(ui, "models_now", lambda _: [model])
    state = client.request("/api/state")[1]
    source = next(s for s in state["model_sources"] if s["source"] == f"connection/{cid}")
    assert source["name"] == "Team account" and source["provider_id"] == "openrouter"
    catalog = client.request("/api/models")[1]
    assert catalog["provider_id"] == "openrouter" and catalog["models"] == [model]
