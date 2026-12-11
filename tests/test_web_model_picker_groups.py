"""The picker groups models by connection and applies choices to the selected conversation."""
from __future__ import annotations

import json
import threading
import time

import pytest

from freehand import session, ui
from freehand.runtime import devinconnect
import test_connections as connections
import test_web_e2e as e2e
import test_web_model_picker as mp
import test_workbench as wb
from test_web_workbench import start

client = wb.client
chrome_page = e2e.chrome_page
CLAUDE, DEEPSEEK = mp.CLAUDE, mp.DEEPSEEK
A_BASE, B_BASE = "https://a.example/v1", "https://b.example/v1"
C_BASE = "https://c.example/v1"
GEMINI = ["gemini-flash", "gemini-pro"]
# the legacy "current" profile of a fresh home: the flat settings, listed by Settings as a connection too
CURRENT_NAME = "OpenAI"
SETUP = "Add a key or sign in under Settings → Models."

# each group of the open panel: its heading, its model rows and its note/loading/error lines
GROUPS = ("[...document.querySelectorAll('.pop.models .model-group')].map((g) => ({"
          "name: g.querySelector('h3')?.textContent, "
          "rows: [...g.querySelectorAll('button')].map((b) => b.title), "
          "notes: [...g.querySelectorAll('p')].map((p) => p.textContent)}))")
CHIP = "document.querySelector('#model .name').textContent"


def services(client, monkeypatch):
    """mp.services' A (default) and B, plus a third connection C with a list of its own. A fresh home also has
    the legacy "current" profile, which no key is saved for in these fixtures."""
    a, b = mp.services(client, monkeypatch)
    c = connections.add(client, "C", {"provider": "openai-chat", "api_base": C_BASE, "model": GEMINI[0],
                                      "auth": "none"})
    monkeypatch.setattr(ui, "models_now", lambda cfg: {A_BASE: [CLAUDE, "shared"],
                                                       B_BASE: [*DEEPSEEK, "shared"],
                                                       C_BASE: [*GEMINI, "shared"]}[cfg["api_base"]])
    return a, b, c


def gate_models(monkeypatch, slow_base):
    """Discovery of *slow_base* waits on the returned Event; the others answer at once."""
    gate = threading.Event()
    lists = ui.models_now

    def models(cfg, *args, **kwargs):
        if cfg.get("api_base") == slow_base:
            gate.wait(30)
        return list(lists(cfg))

    monkeypatch.setattr(ui, "models_now", models)
    monkeypatch.setattr(ui, "list_models", models)
    return gate


def new_page(page):
    page.eval("newConversation()")
    page.wait_for("!view.session && Boolean(view.overview)")


def open_picker(page, groups):
    assert mp.picker(page) == [CLAUDE, "shared"]
    page.wait_for(f"document.querySelectorAll('.pop.models .model-group').length === {groups}")


def groups(page):
    return page.eval(GROUPS)


def choose_group(page, connection, model):
    page.eval(f"[...document.querySelectorAll('.model-groups button')]"
              f".find((b) => b.dataset.connection === {json.dumps(connection)} && b.title === {json.dumps(model)})"
              f".click()")
    page.wait_for(f"modelNow() === {json.dumps(model)} && !document.querySelector('.pop.models')")


def option_labels(page, name):
    e2e._slash(page, f"/{name}")
    page.wait_for(f"Boolean(document.querySelector('.pop.{name}s'))")
    assert page.eval("document.querySelectorAll('.pop').length") == 1
    return page.eval(f"[...document.querySelectorAll('.pop.{name}s [role=menuitemradio]')]"
                     ".map(b => b.textContent.trim())")


def choose_option(page, name, label):
    page.eval(f"[...document.querySelectorAll('.pop.{name}s button')]"
              f".find(b => b.textContent.trim() === {json.dumps(label)}).click()")


def clean(page):
    assert not page.exceptions, page.exceptions
    assert not page.console_errors, page.console_errors


def test_groups_appear_in_existing_and_new_conversations(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    sid = wb.create(client)
    start(page, client, sid)
    assert mp.picker(page) == [CLAUDE, "shared"]
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    assert page.eval("document.querySelector('.model-list button .name').textContent") == f"anthropic:{CLAUDE}"
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    # the search names both boxes, and every named id exists
    assert page.eval("document.querySelector('.pop.models input').getAttribute('aria-controls')") == \
        "model-list model-groups"
    assert page.eval("[...document.querySelector('.pop.models input').getAttribute('aria-controls').split(' ')]"
                     ".every((id) => Boolean(document.getElementById(id)))")
    # every other item of the overview, the legacy "current" profile included (it is Settings' first connection);
    # with no key saved for it, it says so instead of listing models. The groups are drawn in the order their
    # answers arrived, so match by name rather than position.
    got = {g["name"]: g for g in groups(page)}
    assert got == {CURRENT_NAME: {"name": CURRENT_NAME, "rows": [], "notes": [SETUP]},
                   "B": {"name": "B", "rows": [*DEEPSEEK, "shared"], "notes": []},
                   "C": {"name": "C", "rows": [*GEMINI, "shared"], "notes": []}}
    # with one connection in the overview the rows, their order and how a pick works are as before (no groups box,
    # and aria-controls names only the default list); the combobox attributes themselves are new in every picker
    page.eval("closeMenus()")
    assert connections.post(client, operation="delete", id=b, confirm=True)[0] == 200
    assert connections.post(client, operation="delete", id=c, confirm=True)[0] == 200
    assert connections.post(client, operation="delete", id="current", confirm=True)[0] == 200
    page.eval("loadOverview()")
    assert mp.picker(page) == [CLAUDE, "shared"]
    time.sleep(0.3)                                     # the connections check settles; nothing is drawn to wait on
    assert page.eval("document.querySelector('.pop.models .model-groups') === null")
    assert page.eval("document.getElementById('model-groups') === null")
    assert page.eval("document.querySelector('.pop.models input').getAttribute('aria-controls')") == "model-list"
    clean(page)


def test_search_filters_the_groups_too(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    page.eval("document.querySelector('.pop.models input').focus()")
    page.call("Input.insertText", {"text": "gemini"})
    page.wait_for("document.querySelectorAll('.model-groups button').length === 2")
    assert groups(page) == [{"name": CURRENT_NAME, "rows": [], "notes": [SETUP]},
                            {"name": "C", "rows": GEMINI, "notes": []}]   # B is filtered out entirely
    assert not page.eval("Boolean(document.querySelector('.model-list button'))")
    assert page.eval("document.querySelector('.model-groups button.on').title") == GEMINI[0]
    e2e._press(page, "ArrowDown", 40)
    e2e._press(page, "Enter", 13)
    page.wait_for(f"modelNow() === {json.dumps(GEMINI[1])} && !document.querySelector('.pop.models')")
    assert wb.get(client, "connections")[1]["active"] == a
    clean(page)


def test_clicking_a_groups_row_selects_that_connection_for_the_first_message(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    page.eval("chooseNext('reasoning_effort', 'high')")
    choose_group(page, b, DEEPSEEK[1])
    assert page.eval(CHIP) == f"openai-chat:{DEEPSEEK[1]}"
    assert page.eval("effortNow()") == "high"           # the effort pick is kept
    toasts = page.eval("[...document.querySelectorAll('.toast')].map((t) => t.textContent)")
    assert f"Model: openai-chat:{DEEPSEEK[1]}, for this new session" in toasts
    assert wb.get(client, "connections")[1]["active"] == a
    page.eval("ensureSession()")
    cfg = client.hub.controller(page.eval("view.session")).agent.cfg
    assert cfg["connection_id"] == b and cfg["api_base"] == B_BASE and cfg["model"] == DEEPSEEK[1]
    assert cfg["provider"] == "openai-chat" and cfg["reasoning_effort"] == "high"
    assert page.eval("view.state.model_calls") == 0
    assert page.eval(f"modelList('recent', {json.dumps(b)}).includes({json.dumps(DEEPSEEK[1])})")
    clean(page)


def test_switching_providers_keeps_other_conversations_and_shows_supported_options(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, _ = services(client, monkeypatch)
    original_config = client.hub.controller(wb.create(client)).agent.cfg.copy()
    sid, sibling = wb.create(client), wb.create(client)
    real_efforts = session.model_efforts

    def efforts(config, model=None, **options):
        target, _ = session.model_route(config, model)
        return ["low", "max"] if target.get("connection_id") == b else real_efforts(config, model, **options)

    def speeds(config, model=None, **options):
        target, _ = session.model_route(config, model)
        return ["standard", "fast", "ultrafast"] if target.get("connection_id") == b else []

    monkeypatch.setattr(session, "model_efforts", efforts)
    monkeypatch.setattr(session, "model_speeds", speeds)
    gate = gate_models(monkeypatch, B_BASE)
    try:
        start(page, client, sid)
        open_picker(page, 3)
        assert not page.eval("Boolean(document.querySelector('#effort, #speed'))")
        assert not page.eval("Boolean(document.querySelector('.pop.models .efforts, .pop.models .speeds'))")
        page.call("Input.insertText", {"text": "B:sha"})
    finally:
        gate.set()
    page.wait_for("document.querySelector('.model-groups button.on .name')?.textContent === 'openai-chat:shared'")
    e2e._press(page, "Enter", 13)
    page.wait_for(f"view.state.source === 'connection/{b}' && view.state.model === 'shared'")
    assert mp.picker(page) == ["shared", *DEEPSEEK]
    assert option_labels(page, "effort") == ["Low", "Max"]
    assert option_labels(page, "speed") == ["Standard", "Fast", "Ultrafast"]
    assert page.eval("document.querySelector('.pop.speeds [aria-checked=true]').textContent.trim()") == "Standard"
    choose_option(page, "speed", "Ultrafast")
    page.wait_for("view.state.speed === 'ultrafast'")
    assert option_labels(page, "effort") == ["Low", "Max"]
    choose_option(page, "effort", "Low")
    page.wait_for("view.state.reasoning_effort === 'low'")
    cfg = client.hub.controller(sid).agent.cfg
    assert cfg["provider"] == "openai-chat" and cfg["api_base"] == B_BASE
    assert cfg["speed"] == "ultrafast" and cfg["reasoning_effort"] == "low"
    assert connections.state(client)["active"] == a
    assert client.hub.controller(sibling).agent.cfg == original_config
    clean(page)


@pytest.mark.parametrize("existing", [False, True], ids=["draft", "existing"])
def test_devin_picker_lists_families_and_slash_options_select_the_requested_variant(
        client, chrome_page, monkeypatch, existing):
    page = chrome_page
    a, _, _ = services(client, monkeypatch)
    models = ["swe-2-1-medium", "swe-2-1-medium-fast", "swe-2-1-high", "swe-2-1-max-fast",
              "swe-2-flash-medium", "swe-2-flash-high"]
    selectors = []

    def reply(key, payload, *args, **kwargs):
        selectors.append(payload["selector"])
        yield {"kind": "text", "text": "Devin fixture reply"}

    lists = ui.models_now
    monkeypatch.setenv("DEVIN_API_KEY", "fixture-only")
    monkeypatch.setattr(devinconnect, "stream_chat", reply)
    monkeypatch.setattr(ui, "models_now", lambda cfg: models if cfg["provider"] == "devin" else lists(cfg))
    monkeypatch.setattr(session, "devin_models", lambda cfg: models if cfg["provider"] == "devin" else [])
    start(page, client, wb.create(client))
    if not existing:
        new_page(page)
    mp.picker(page)
    rows = "[...document.querySelectorAll('.model-groups button[data-source=devin] .name')].map(n => n.textContent)"
    page.wait_for(f"{rows}.length > 0")
    assert page.eval(rows) == ["devin:swe-2-1", "devin:swe-2-flash"]
    page.call("Input.insertText", {"text": "devin:swe-2-1"})
    assert page.eval(rows) == ["devin:swe-2-1"]
    e2e._press(page, "Enter", 13)
    page.wait_for("modelNow() === 'swe-2-1' && !document.querySelector('.pop.models')")
    assert page.eval("[effortNow(), speedNow()]") == ["medium", "standard"]
    assert option_labels(page, "effort") == ["Medium", "High"]
    choose_option(page, "effort", "High")
    page.wait_for("effortNow() === 'high'")
    e2e._slash(page, "/speed")
    assert not page.eval("Boolean(document.querySelector('.pop.speeds'))")
    assert option_labels(page, "effort") == ["Medium", "High"]
    choose_option(page, "effort", "Medium")
    page.wait_for("effortNow() === 'medium'")
    assert option_labels(page, "speed") == ["Standard", "Fast"]
    choose_option(page, "speed", "Fast")
    page.wait_for("speedNow() === 'fast'")
    assert option_labels(page, "effort") == ["Medium", "Max"]
    choose_option(page, "effort", "Max")
    page.wait_for("effortNow() === 'max'")
    e2e._type(page, "Use the selected settings")
    e2e._press(page, "Enter", 13)
    page.wait_for("view.state && !view.state.busy && log.textContent.includes('Devin fixture reply')")
    cfg = client.hub.controller(page.eval("view.session")).agent.cfg
    assert cfg["provider"] == "devin" and cfg["model"] == "swe-2-1"
    assert cfg["devin_effort"] == "max" and cfg["speed"] == "fast"
    assert selectors == ["swe-2-1-max-fast"]
    assert connections.state(client)["active"] == a
    clean(page)


def test_legacy_devin_variant_marks_its_family_current(client, chrome_page, monkeypatch):
    models = ["swe-2-1-medium", "swe-2-1-medium-fast", "swe-2-1-high"]
    monkeypatch.setenv("DEVIN_API_KEY", "fixture-only")
    monkeypatch.setattr(ui, "models_now", lambda cfg: models)
    monkeypatch.setattr(session, "devin_models", lambda cfg: models)
    session.save_setting("provider", "devin")
    session.save_setting("model", "swe-2-1-medium-fast")
    sid = wb.create(client)
    page = chrome_page
    start(page, client, sid)
    assert page.eval(CHIP) == "devin:swe-2-1"
    assert mp.picker(page) == ["swe-2-1"]
    assert page.eval("document.querySelector('.model-list button[aria-selected=true]').title") == "swe-2-1"
    assert option_labels(page, "speed") == ["Standard", "Fast"]
    assert page.eval("document.querySelector('.pop.speeds [aria-checked=true]').textContent") == "Fast"
    assert client.hub.controller(sid).agent.cfg["model"] == "swe-2-1-medium-fast"
    clean(page)


def test_enter_on_a_group_row_switches_connections_too(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    # the rows' order follows the answers' arrival; walk down until B's first row is the highlight, then Enter
    for _ in range(8):
        if page.eval("document.querySelector('.pop.models button.on')?.dataset.connection") == b:
            break
        e2e._press(page, "ArrowDown", 40)
    assert page.eval("document.querySelector('.pop.models button.on')?.dataset.connection") == b
    assert page.eval("document.querySelector('.pop.models button.on')?.title") == DEEPSEEK[0]
    e2e._press(page, "Enter", 13)
    page.wait_for(f"modelNow() === {json.dumps(DEEPSEEK[0])} && !document.querySelector('.pop.models')")
    assert wb.get(client, "connections")[1]["active"] == a
    assert page.eval(CHIP) == f"openai-chat:{DEEPSEEK[0]}"
    page.eval("ensureSession()")
    cfg = client.hub.controller(page.eval("view.session")).agent.cfg
    assert cfg["connection_id"] == b and cfg["model"] == DEEPSEEK[0] and cfg["api_base"] == B_BASE
    assert page.eval("view.state.model_calls") == 0
    clean(page)


def test_a_shared_model_is_marked_current_only_in_the_default_list(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    # exactly one row is marked current, the default connection's pick, even where other groups list the same id
    assert page.eval("document.querySelectorAll('.pop.models button.current').length") == 1
    assert page.eval("document.querySelector('.pop.models button.current').title") == CLAUDE
    assert page.eval("[...document.querySelectorAll('.model-groups button')].every((b) => "
                     "!b.classList.contains('current') && b.getAttribute('aria-selected') === 'false')")
    # a star in B's group is B's own: the default list's namesake is not starred, and once B is the default its
    # favorites show up
    page.eval(f"[...document.querySelectorAll('.model-groups button')]"
              f".find((b) => b.dataset.connection === {json.dumps(b)} && b.title === 'shared')"
              ".querySelector('.star').click()")
    assert page.eval(f"modelList('favorites', {json.dumps(b)})") == ["shared"]
    assert page.eval(f"modelList('favorites', {json.dumps(a)})") == []
    assert page.eval("document.querySelector('.model-list button[title=\"shared\"] .star.on')") is None
    page.eval("closeMenus()")
    assert connections.post(client, operation="activate", id=b)[0] == 200
    page.eval("loadOverview(); newConversation()")
    page.wait_for("!view.session && Boolean(view.overview)")
    assert mp.picker(page) == ["shared", *DEEPSEEK]
    page.wait_for("document.querySelector('.model-heading').textContent === 'B · Default'")
    clean(page)


def test_every_connection_lists_its_own_favorites_then_recent_models_first(client, chrome_page, monkeypatch):
    # the default list is one more group: named for its connection, ordered like the others, and with no
    # Favorites/Recent headings that would read as every connection's
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    page.eval(f"keepModelList('favorites', {json.dumps(b)}, ['shared']);"
              f"keepModelList('recent', {json.dumps(b)}, [{json.dumps(DEEPSEEK[1])}]);"
              f"keepModelList('favorites', {json.dumps(a)}, []); keepModelList('recent', {json.dumps(a)}, [])")
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    got = {g["name"]: g["rows"] for g in groups(page)}
    assert got["B"] == ["shared", DEEPSEEK[1], DEEPSEEK[0]]
    assert got["C"] == [*GEMINI, "shared"]
    assert page.eval(mp.HEADINGS) == ["A · Default"]
    clean(page)


def test_a_slow_connection_shows_its_own_loading_row_without_holding_back_the_others(
        client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    gate = gate_models(monkeypatch, B_BASE)
    try:
        start(page, client, wb.create(client))
        new_page(page)
        open_picker(page, 3)
        page.wait_for("document.querySelectorAll('.model-groups button').length === 3")    # C answered, B did not
        # the answered group is drawn first, the still-loading one below it: a late answer appends, never inserts
        got = groups(page)
        assert got == [{"name": CURRENT_NAME, "rows": [], "notes": [SETUP]},
                       {"name": "C", "rows": [*GEMINI, "shared"], "notes": []},
                       {"name": "B", "rows": [], "notes": ["Loading models…"]}]
        # closed and reopened while B is still slow: the first panel's late answer never reaches the second panel
        page.eval("closeMenus(); pickModel()")
        page.wait_for("document.querySelectorAll('.model-groups button').length === 3")
        assert groups(page)[2]["notes"] == ["Loading models…"]
        gate.set()
        page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
        assert groups(page) == [{"name": CURRENT_NAME, "rows": [], "notes": [SETUP]},
                                {"name": "C", "rows": [*GEMINI, "shared"], "notes": []},
                                {"name": "B", "rows": [*DEEPSEEK, "shared"], "notes": []}]
    finally:
        gate.set()
    clean(page)


def test_a_late_group_answer_is_not_drawn_into_a_reopened_panel(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    page.eval("closeMenus(); window.realFetch = window.fetch; window.groupRequests = []; "
              "fetch = (url, opts) => String(url).includes('/models?source=') "
              "? new Promise((resolve, reject) => groupRequests.push({url, resolve, reject})) : realFetch(url, opts)")
    page.eval("pickModel()")
    page.wait_for("groupRequests.length === 2")
    assert groups(page) == [{"name": CURRENT_NAME, "rows": [], "notes": [SETUP]},
                            {"name": "B", "rows": [], "notes": ["Loading models…"]},
                            {"name": "C", "rows": [], "notes": ["Loading models…"]}]
    page.eval("closeMenus(); pickModel()")
    page.wait_for("groupRequests.length === 4")
    page.eval("groupRequests[2].resolve(new Response(JSON.stringify({models: ['b-one', 'b-two'], "
              "current: 'b-one'}), {status: 200})); "
              "groupRequests[3].resolve(new Response(JSON.stringify({models: ['c-one'], "
              "current: 'c-one'}), {status: 200}))")
    page.wait_for("document.querySelectorAll('.model-groups button').length === 3")
    # the first panel's answers arriving now belong to a dead panel and must change nothing
    page.eval("groupRequests[0].resolve(new Response(JSON.stringify({models: ['stale-b'], "
              "current: 'stale-b'}), {status: 200})); "
              "groupRequests[1].resolve(new Response(JSON.stringify({models: ['stale-c'], "
              "current: 'stale-c'}), {status: 200}))")
    time.sleep(0.4)
    assert groups(page) == [{"name": CURRENT_NAME, "rows": [], "notes": [SETUP]},
                            {"name": "B", "rows": ["b-one", "b-two"], "notes": []},
                            {"name": "C", "rows": ["c-one"], "notes": []}]
    page.eval("fetch = realFetch")
    clean(page)


def test_a_failing_connection_shows_its_error_inline_and_the_rest_still_work(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    lists = ui.models_now

    def models(cfg, *args, **kwargs):
        if cfg.get("api_base") == C_BASE:
            raise LookupError("No discovery on this fixture")
        return list(lists(cfg))

    monkeypatch.setattr(ui, "models_now", models)
    monkeypatch.setattr(ui, "list_models", models)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 3"
                  " && document.querySelectorAll('.model-groups p').length === 2")
    got = {g["name"]: g for g in groups(page)}
    assert got[CURRENT_NAME] == {"name": CURRENT_NAME, "rows": [], "notes": [SETUP]}
    assert got["B"] == {"name": "B", "rows": [*DEEPSEEK, "shared"], "notes": []}
    assert got["C"]["rows"] == []
    # the server's categorised message, inline (a fixture's raw text never leaves the server)
    assert got["C"]["notes"][0] == "Credentials are unavailable. Check the key variable or sign in again."
    choose_group(page, b, DEEPSEEK[0])              # the panel and the other groups keep working
    assert wb.get(client, "connections")[1]["active"] == a
    clean(page)


def test_a_connection_without_a_default_model_can_be_picked(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    d = connections.add(client, "D", {"provider": "openai-chat", "api_base": "https://d.example/v1",
                                      "auth": "none"})
    lists = ui.models_now

    def models(cfg, *args, **kwargs):
        return list(lists(cfg)) if cfg["api_base"] != "https://d.example/v1" else ["d-one", "d-two"]

    monkeypatch.setattr(ui, "models_now", models)
    monkeypatch.setattr(ui, "list_models", models)
    assert connections.post(client, operation="activate", id=d)[0] == 400     # no default model yet
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 4)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 8")
    assert {g["name"] for g in groups(page)} == {CURRENT_NAME, "B", "C", "D"}
    choose_group(page, d, "d-two")
    toasts = page.eval("[...document.querySelectorAll('.toast')].map((t) => t.textContent)")
    assert "Model: openai-chat:d-two, for this new session" in toasts
    assert wb.get(client, "connections")[1]["active"] == a
    assert page.eval(CHIP) == "openai-chat:d-two"
    page.eval("ensureSession()")
    cfg = client.hub.controller(page.eval("view.session")).agent.cfg
    assert cfg["connection_id"] == d and cfg["model"] == "d-two"
    assert cfg["api_base"] == "https://d.example/v1" and page.eval("view.state.model_calls") == 0
    clean(page)


def test_a_typed_custom_name_still_applies_to_the_default_connection(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.eval("document.querySelector('.pop.models input').focus()")
    page.call("Input.insertText", {"text": "typed-private"})
    assert page.eval("document.querySelector('.model-list button').textContent") == "anthropic:typed-private"
    e2e._press(page, "Enter", 13)
    page.wait_for("modelNow() === 'typed-private' && !document.querySelector('.pop.models')")
    assert wb.get(client, "connections")[1]["active"] == a          # the default connection is unchanged
    page.eval("ensureSession()")
    cfg = client.hub.controller(page.eval("view.session")).agent.cfg
    assert cfg["connection_id"] == a and cfg["model"] == "typed-private"
    assert page.eval("view.state.model_calls") == 0
    clean(page)


def test_settings_changes_show_up_when_the_panel_is_opened_again(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    # A's saved key variable (mutate gives custom connections their own), so its group lists models once not default
    monkeypatch.setenv(f"FREEHAND_CONNECTION_{a.upper()}_API_KEY", "fake-env")
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.eval("closeMenus()")
    assert connections.post(client, id=c, name="Gamma", config={"provider": "openai-chat", "api_base": C_BASE,
                            "auth": "none", "model": GEMINI[0]})[0] == 200    # renamed in Settings
    assert connections.post(client, operation="delete", id=b, confirm=True)[0] == 200    # deleted in Settings
    page.eval("loadOverview()")
    open_picker(page, 2)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 3")
    assert groups(page) == [{"name": CURRENT_NAME, "rows": [], "notes": [SETUP]},
                            {"name": "Gamma", "rows": [*GEMINI, "shared"], "notes": []}]
    page.eval("closeMenus()")
    assert connections.post(client, operation="activate", id=c)[0] == 200    # the default changed elsewhere
    page.eval("loadOverview()")
    assert mp.picker(page) == [*GEMINI, "shared"]
    page.wait_for("document.querySelectorAll('.model-groups button').length === 2")
    assert groups(page) == [{"name": CURRENT_NAME, "rows": [], "notes": [SETUP]},
                            {"name": "A", "rows": [CLAUDE, "shared"], "notes": []}]
    clean(page)


def test_enter_right_after_opening_cannot_switch_from_a_namesake_group_row(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    # the default connection does not list its current model (typed earlier); B's group lists the same id
    monkeypatch.setattr(ui, "models_now", lambda cfg: {A_BASE: [CLAUDE, "shared"],
                                                       B_BASE: [*DEEPSEEK, "shared", "custom-x"],
                                                       C_BASE: [*GEMINI, "shared"]}[cfg["api_base"]])
    start(page, client, wb.create(client))
    new_page(page)
    page.eval("chooseNext('model', 'custom-x')")
    assert page.eval("modelNow()") == "custom-x"
    page.eval("window.realApi = api; window.connectionCalls = []; "
              "api = (u, b) => (u === '/api/workbench/connection' && connectionCalls.push(b), realApi(u, b))")
    assert mp.picker(page) == [CLAUDE, "shared"]
    page.wait_for("document.querySelectorAll('.model-groups button').length === 7")
    # the initial highlight is a row of the default list, never B's namesake group row
    assert page.eval("document.querySelector('.model-list button.on')?.title") == CLAUDE
    assert page.eval("document.querySelectorAll('.model-groups button.on').length") == 0
    e2e._press(page, "Enter", 13)
    page.wait_for(f"modelNow() === {json.dumps(CLAUDE)} && !document.querySelector('.pop.models')")
    assert page.eval("connectionCalls") == []          # no activation request: the connection did not switch
    assert wb.get(client, "connections")[1]["active"] == a
    toasts = page.eval("[...document.querySelectorAll('.toast')].map((t) => t.textContent)")
    assert f"Model: anthropic:{CLAUDE}, for this new session" in toasts
    page.eval("api = realApi")
    clean(page)


def test_a_star_click_in_a_group_rehighlights_that_groups_row(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    # star C's "shared": the highlight returns to that group's row, not to the first namesake (the default list's)
    page.eval(f"[...document.querySelectorAll('.model-groups button')]"
              f".find((b) => b.dataset.connection === {json.dumps(c)} && b.title === 'shared')"
              ".querySelector('.star').click()")
    assert page.eval(f"modelList('favorites', {json.dumps(c)})") == ["shared"]
    assert page.eval("document.querySelector('.model-groups button.on')?.title") == "shared"
    assert page.eval("document.querySelector('.model-groups button.on')?.dataset.connection") == c
    assert page.eval("document.querySelectorAll('.model-list button.on').length") == 0
    # and starring the default list's own namesake row (A's, apart from C's) re-highlights that one
    page.eval("document.querySelector('.model-list button[title=\"shared\"]').querySelector('.star').click()")
    assert page.eval(f"modelList('favorites', {json.dumps(a)})") == ["shared"]
    assert page.eval(f"modelList('favorites', {json.dumps(c)})") == ["shared"]
    assert page.eval("document.querySelector('.model-list button.on')?.title") == "shared"
    assert page.eval("document.querySelectorAll('.model-groups button.on').length") == 0
    clean(page)


def test_the_grouped_panel_in_chinese_shows_no_untranslated_chrome(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    d = connections.add(client, "D", {"provider": "openai-chat", "api_base": "https://d.example/v1",
                                      "auth": "none"})
    lists = ui.models_now

    def models(cfg, *args, **kwargs):
        return list(lists(cfg)) if cfg["api_base"] != "https://d.example/v1" else ["d-one", "d-two"]

    monkeypatch.setattr(ui, "models_now", models)
    monkeypatch.setattr(ui, "list_models", models)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 4)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 8")
    page.eval("freehandLanguage('zh')")
    page.wait_for("[...document.querySelectorAll('.model-groups p')].some((p) => "
                  "p.textContent.includes('设置 → 模型'))")
    assert page.eval("document.querySelector('.pop.models input').placeholder") == "搜索模型"
    assert page.eval("document.querySelector('.model-list').getAttribute('aria-label')") == "模型"
    assert page.eval("document.querySelector('.model-groups').getAttribute('aria-label')") == "其他连接的模型"
    page.wait_for("document.querySelector('.model-heading').textContent === 'A · 默认'")
    choose_group(page, b, DEEPSEEK[1])
    page.wait_for("[...document.querySelectorAll('.toast')].some((t) => "
                  f"t.textContent.includes('模型：openai-chat:{DEEPSEEK[1]}，用于这个新会话'))")
    page.eval("pickModel()")
    page.wait_for("!view.modelsLoading"
                  " && document.querySelectorAll('.pop.models .model-group').length === 4")
    page.wait_for("document.querySelectorAll('.model-groups button').length === 8")
    choose_group(page, d, "d-two")
    page.wait_for("[...document.querySelectorAll('.toast')].some((t) => "
                  "t.textContent.includes('模型：openai-chat:d-two，用于这个新会话'))")
    assert wb.get(client, "connections")[1]["active"] == a
    clean(page)


ON = ("(() => { const b = document.querySelector('.pop.models button.on');"
      " return b && {title: b.title, connection: b.dataset.connection || null}; })()")


def test_picking_after_an_edit_elsewhere_does_not_overwrite_it(client, chrome_page, monkeypatch):
    # Edits to the profile made while the picker was open survive the draft model choice.
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    d = connections.add(client, "D", {"provider": "openai-chat", "api_base": "https://d.example/v1",
                                      "auth": "none"})
    lists = ui.models_now

    def models(cfg, *args, **kwargs):
        return ["d-one", "d-two"] if cfg["api_base"] == "https://d.example/v1" else list(lists(cfg))

    monkeypatch.setattr(ui, "models_now", models)
    monkeypatch.setattr(ui, "list_models", models)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 4)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 8")
    # another window's Settings: D renamed, moved, given a processing tier; still no model
    edited = {"provider": "openai-chat", "api_base": "https://d2.example/v1", "auth": "none",
              "service_tier": "flex"}
    assert connections.post(client, id=d, name="D moved", config=edited)[0] == 200
    choose_group(page, d, "d-two")
    item = next(i for i in connections.state(client)["items"] if i["id"] == d)
    assert item["name"] == "D moved" and item["config"]["api_base"] == "https://d2.example/v1"
    assert item["config"].get("service_tier") == "flex" and not item["config"].get("model")
    assert connections.state(client)["active"] == a
    toasts = page.eval("[...document.querySelectorAll('.toast')].map((t) => t.textContent)")
    assert "Model: openai-chat:d-two, for this new session" in toasts
    clean(page)


def test_a_draft_provider_choice_survives_another_windows_default_change(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    choose_group(page, b, DEEPSEEK[1])
    assert connections.post(client, operation="activate", id=c)[0] == 200
    page.eval("loadOverview()")
    assert page.eval(CHIP) == f"openai-chat:{DEEPSEEK[1]}"
    page.eval("ensureSession()")
    cfg = client.hub.controller(page.eval("view.session")).agent.cfg
    assert cfg["connection_id"] == b and cfg["model"] == DEEPSEEK[1]
    assert connections.state(client)["active"] == c
    clean(page)


def test_a_slow_default_connection_does_not_hold_back_the_groups(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    gate = gate_models(monkeypatch, A_BASE)
    try:
        start(page, client, wb.create(client))
        new_page(page)
        page.eval("closeMenus(); pickModel()")
        # the default connection's list is still loading; the other connections' groups are already there
        page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
        assert page.eval("document.querySelector('.model-list p')?.textContent") == "Loading models…"
        got = {g["name"]: g for g in groups(page)}
        assert got["B"]["rows"] == [*DEEPSEEK, "shared"] and got["C"]["rows"] == [*GEMINI, "shared"]
        gate.set()
        page.wait_for("!view.modelsLoading && document.querySelectorAll('.model-list button').length === 2")
        assert mp.picker(page) == [CLAUDE, "shared"]
    finally:
        gate.set()
    clean(page)


def test_a_late_group_answer_keeps_the_keyboard_highlight(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    gate = gate_models(monkeypatch, B_BASE)
    try:
        start(page, client, wb.create(client))
        new_page(page)
        open_picker(page, 3)
        page.wait_for("document.querySelectorAll('.model-groups button').length === 3")   # C in, B loading
        e2e._press(page, "ArrowDown", 40)              # CLAUDE -> shared
        e2e._press(page, "ArrowDown", 40)              # -> C's first row
        moved_to = page.eval(ON)
        assert moved_to == {"title": GEMINI[0], "connection": c}
        gate.set()
        page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
        assert page.eval(ON) == moved_to               # B's answer did not move the highlight
        e2e._press(page, "Enter", 13)
        page.wait_for(f"modelNow() === {json.dumps(GEMINI[0])} && !document.querySelector('.pop.models')")
        assert wb.get(client, "connections")[1]["active"] == a
    finally:
        gate.set()
    clean(page)


def click_at(page, x, y):
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        page.call("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})


def test_a_late_group_answer_does_not_move_rows_under_the_pointer(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    monkeypatch.setenv(f"FREEHAND_CONNECTION_{a.upper()}_API_KEY", "fake-env")
    gate = gate_models(monkeypatch, B_BASE)
    try:
        start(page, client, wb.create(client))
        new_page(page)
        page.eval("document.getElementById('model').click()")
        page.wait_for("document.querySelectorAll('.model-groups button').length === 3")    # C in, B loading
        time.sleep(0.4)
        target = page.eval(f"(() => {{ const b = [...document.querySelectorAll('.model-groups button')]"
                           f".find((b) => b.dataset.connection === {json.dumps(c)} && b.title === 'gemini-flash');"
                           " const r = b.getBoundingClientRect();"
                           " return {x: r.left + 20, y: r.top + r.height / 2}; })()")
        page.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": target["x"], "y": target["y"]})
        gate.set()                                     # B answers while the pointer rests on C's row
        page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
        under = page.eval(f"(() => {{ const b = document.elementFromPoint({target['x']}, {target['y']})"
                          ".closest('button'); return b && {title: b.title, connection: b.dataset.connection}; })()")
        assert under == {"title": "gemini-flash", "connection": c}     # the row did not move under the pointer
        click_at(page, target["x"], target["y"])
        page.wait_for("!document.querySelector('.pop.models')")
        time.sleep(0.5)
        assert wb.get(client, "connections")[1]["active"] == a
    finally:
        gate.set()
    clean(page)


def test_short_windows_keep_the_panel_off_the_chip(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    monkeypatch.setenv(f"FREEHAND_CONNECTION_{a.upper()}_API_KEY", "fake-env")
    lists = ui.models_now
    many = [f"a-model-{k}" for k in range(40)]
    monkeypatch.setattr(ui, "models_now", lambda cfg: many if cfg["api_base"] == A_BASE else list(lists(cfg)))
    start(page, client, wb.create(client))
    new_page(page)
    geo = ("(() => { const r = (n) => n && n.getBoundingClientRect();"
           " const chip = r(document.getElementById('model')), pop = r(document.querySelector('.pop.models'));"
           " return {pop_bottom: pop.bottom, chip_top: chip.top, vh: innerHeight}; })()")
    for w, h in ((1280, 600), (1280, 500), (1280, 440)):
        page.set_viewport(w, h)
        page.eval("closeMenus()")
        page.eval("document.getElementById('model').click()")
        page.wait_for("!view.modelsLoading && document.querySelectorAll('.model-groups button').length === 6")
        time.sleep(0.4)
        out = page.eval(geo)
        assert out["pop_bottom"] <= out["chip_top"] + 1, (w, h, out)   # the panel never covers the chip
        assert out["pop_bottom"] <= out["vh"], (w, h, out)             # and never runs off screen
    clean(page)


def test_namesake_options_are_distinguished_by_their_group(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    page.call("Accessibility.enable", {})
    tree = page.call("Accessibility.getFullAXTree", {})["nodes"]
    by_id = {n["nodeId"]: n for n in tree}
    parent = {}
    for n in tree:
        for ch in n.get("childIds", []):
            parent[ch] = n["nodeId"]
    out = []
    for n in tree:
        role = (n.get("role") or {}).get("value")
        name = (n.get("name") or {}).get("value")
        if role == "option" and name in ("anthropic:shared", "openai-chat:shared"):
            chain, cur = [], parent.get(n["nodeId"])
            while cur and len(chain) < 6:
                p = by_id[cur]
                chain.append([(p.get("role") or {}).get("value"), (p.get("name") or {}).get("value")])
                if chain[-1][0] in ("listbox", "dialog"):
                    break
                cur = parent.get(cur)
            out.append({"name": name, "ancestors": chain})
    assert [o["name"] for o in out].count("anthropic:shared") == 1
    chat_rows = [o for o in out if o["name"] == "openai-chat:shared"]
    assert len(chat_rows) == 2
    assert {name for row in chat_rows for role, name in row["ancestors"] if role == "group"} == {"B", "C"}


def test_an_exact_id_another_connection_lists_is_highlighted_there(client, chrome_page, monkeypatch):
    # typing an id that the default connection does not list but a group does: the group's row is the highlight,
    # instead of the typed row on the default connection.
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    page.eval("document.querySelector('.pop.models input').focus()")
    page.call("Input.insertText", {"text": DEEPSEEK[0]})
    page.wait_for("document.querySelectorAll('.model-groups button').length === 1")
    on = page.eval("(() => { const b = document.querySelector('.pop.models button.on');"
                   " return {title: b.title, connection: b.dataset.connection}; })()")
    assert on["title"] == DEEPSEEK[0] and on["connection"] == b
    assert not page.eval("Boolean(document.querySelector('.model-list button'))")
    e2e._press(page, "Enter", 13)
    page.wait_for(f"modelNow() === {json.dumps(DEEPSEEK[0])} && !document.querySelector('.pop.models')")
    assert wb.get(client, "connections")[1]["active"] == a
    page.eval("ensureSession()")
    cfg = client.hub.controller(page.eval("view.session")).agent.cfg
    assert cfg["connection_id"] == b and cfg["model"] == DEEPSEEK[0]
    clean(page)


def test_group_rows_are_styled_like_default_rows(client, chrome_page, monkeypatch):
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    lists = ui.models_now
    monkeypatch.setattr(ui, "models_now", lambda cfg: ["acme/gemini-pro", *GEMINI]
                        if cfg["api_base"] == C_BASE else list(lists(cfg)))
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    time.sleep(0.4)                                     # let any pending draw settle before measuring pixels
    style = ("((b) => { const s = getComputedStyle(b);"
             " return {justify: s.justifyContent, gap: s.columnGap, radius: s.borderTopLeftRadius}; })")
    default_row = page.eval(f"{style}(document.querySelector('.model-list button[title=\"{CLAUDE}\"]'))")
    group_row = page.eval(f"{style}(document.querySelector('.model-groups button[title=\"acme/gemini-pro\"]'))")
    assert group_row == default_row
    clean(page)


def test_a_keyless_openai_chat_connection_lists_models_in_its_group(client, chrome_page, monkeypatch):
    # the "Custom compatible service" preset saves auth "api_key"; without a key the connection still lists and
    # runs, so its group must show its models, not the "add a key" note — while Settings keeps showing it as not
    # ready, exactly as on main
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    e = connections.add(client, "Local vLLM", {"provider": "openai-chat", "api_base": "http://localhost:8000/v1",
                                                "auth": "api_key"})
    lists = ui.models_now

    def models(cfg, *args, **kwargs):
        return list(lists(cfg)) if cfg["api_base"] != "http://localhost:8000/v1" else ["qwen-local", "qwen-big"]

    monkeypatch.setattr(ui, "models_now", models)
    monkeypatch.setattr(ui, "list_models", models)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 4)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 8")
    got = {g["name"]: g for g in groups(page)}
    assert got["Local vLLM"]["rows"] == ["qwen-local", "qwen-big"] and got["Local vLLM"]["notes"] == []
    # Settings → Models still reports it as not ready (the same status text main shows for a keyless connection)
    page.eval("closeMenus(); void openSettings('account')")
    page.wait_for("Boolean(document.querySelector('#dialog .model-conn'))")
    state = page.eval(f"[...document.querySelectorAll('#dialog .model-conn')]"
                      f".find((r) => r.dataset.connection === {json.dumps(e)}).querySelector('.state').textContent")
    assert state == "Needs an API key"
    clean(page)


def test_typing_after_navigating_moves_the_highlight_to_the_first_match(client, chrome_page, monkeypatch):
    # on main, a changed query highlights its first match; arrowing first must not pin the old row
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    start(page, client, wb.create(client))
    new_page(page)
    open_picker(page, 3)
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    e2e._press(page, "ArrowDown", 40)
    e2e._press(page, "ArrowDown", 40)                  # a group row (B's or C's first, whichever answered first)
    assert page.eval("document.querySelector('.pop.models button.on')?.dataset.connection") is not None
    page.call("Input.insertText", {"text": "sh"})      # that row's model still matches, others do too
    page.wait_for("document.querySelector('.pop.models input').value === 'sh'")
    on = page.eval("(() => { const b = document.querySelector('.pop.models button.on');"
                   " return {title: b.title, connection: b.dataset.connection || null}; })()")
    assert on == {"title": "shared", "connection": None}        # the first match, in the default list
    clean(page)


def test_typing_an_exact_id_of_a_group_wins_over_a_prefix_match_of_the_default_list(
        client, chrome_page, monkeypatch):
    # the default list offers "d-twox", another connection lists "d-two": typing "d-two" must highlight the
    # exact group row, not the default list's prefix match, so Enter switches to that connection
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    monkeypatch.setattr(ui, "models_now", lambda cfg: {A_BASE: [CLAUDE, "shared", "d-twox"],
                                                       B_BASE: [*DEEPSEEK, "d-two"],
                                                       C_BASE: [*GEMINI, "shared"]}[cfg["api_base"]])
    start(page, client, wb.create(client))
    new_page(page)
    page.eval("closeMenus(); pickModel()")
    page.wait_for("!view.modelsLoading")
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    page.call("Input.insertText", {"text": "d-two"})
    page.wait_for("document.querySelectorAll('.model-groups button').length === 1")
    on = page.eval("(() => { const b = document.querySelector('.pop.models button.on');"
                   " return {title: b.title, connection: b.dataset.connection || null}; })()")
    assert on == {"title": "d-two", "connection": b}
    assert page.eval("document.querySelector('.model-list button').title") == "d-twox"   # kept, not preselected
    e2e._press(page, "Enter", 13)
    page.wait_for("modelNow() === 'd-two' && !document.querySelector('.pop.models')")
    assert wb.get(client, "connections")[1]["active"] == a
    page.eval("ensureSession()")
    cfg = client.hub.controller(page.eval("view.session")).agent.cfg
    assert cfg["connection_id"] == b and cfg["model"] == "d-two"
    clean(page)


def test_typing_an_id_the_default_list_also_lists_stays_on_the_default_connection(
        client, chrome_page, monkeypatch):
    # An exact default model wins over namesakes on other connections and a recent prefix match in the default list.
    page = chrome_page
    a, b, c = services(client, monkeypatch)
    lists = ui.models_now
    monkeypatch.setattr(ui, "models_now", lambda cfg: [*lists(cfg), "shared-preview"]
                        if cfg["api_base"] == A_BASE else lists(cfg))
    start(page, client, wb.create(client))
    new_page(page)
    page.eval(f"keepModelList('recent', {json.dumps(a)}, ['shared-preview'])")
    assert mp.picker(page) == ["shared-preview", CLAUDE, "shared"]
    page.wait_for("document.querySelectorAll('.model-groups button').length === 6")
    page.eval("window.realApi = api; window.connectionCalls = []; "
              "api = (u, b) => (u === '/api/workbench/connection' && connectionCalls.push(b), realApi(u, b))")
    page.eval("document.querySelector('.pop.models input').focus()")
    page.call("Input.insertText", {"text": "anthropic:shared"})
    rows = ".pop.models button.on"
    page.wait_for(f"document.querySelectorAll('{rows}').length === 1")
    on = page.eval(f"(() => {{ const b = document.querySelector('{rows}');"
                   " return {title: b.title, connection: b.dataset.connection || null}; })()")
    assert on == {"title": "shared", "connection": None}    # the default list's own row, not a group's
    e2e._press(page, "Enter", 13)
    page.wait_for("modelNow() === 'shared' && !document.querySelector('.pop.models')")
    assert page.eval("connectionCalls") == []               # no activation: the connection did not switch
    assert wb.get(client, "connections")[1]["active"] == a
    page.eval("api = realApi")
    clean(page)
