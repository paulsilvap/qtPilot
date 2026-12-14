"""qtpilot_run_steps: find, act, wait and read in one tool call."""

from __future__ import annotations

import json
from collections.abc import Callable
from unittest.mock import patch

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from qtpilot.connection import ProbeError
from qtpilot.server import create_server

OBJECT_NOT_FOUND = -32001
PROPERTY_NOT_FOUND = -32010


class FakeApp:
    """A probe stand-in: objects with properties, keyed by numeric ID."""

    is_connected = True

    def __init__(self) -> None:
        self.objects: dict[str, dict[str, object]] = {}
        self.calls: list[tuple[str, dict]] = []
        self.on_call: Callable[[str, dict], None] = lambda method, params: None

    def add(self, number: int, class_name: str, **properties: object) -> None:
        self.objects[f"#{number}"] = {"className": class_name, **properties}

    def actions(self) -> list[tuple[str, dict]]:
        return [c for c in self.calls if c[0] not in ("qt.objects.search", "qt.properties.get")]

    async def call(self, method: str, params: dict | None = None, **_: object) -> dict:
        params = params or {}
        self.calls.append((method, params))
        self.on_call(method, params)
        if method == "qt.objects.search":
            wanted = params.get("properties", {})
            found = [
                {"objectId": f"Window/{o['className']}", "numericId": int(key[1:])}
                for key, o in self.objects.items()
                if params.get("className") in (None, o["className"], o.get("base"))
                and all(o.get(k) == v for k, v in wanted.items())
            ]
            return {"meta": {}, "result": {"objects": found, "count": len(found)}}
        target = self.objects.get(params.get("objectId", ""))
        if target is None:
            raise ProbeError(f"Object not found: {params.get('objectId')}", OBJECT_NOT_FOUND)
        if method == "qt.properties.get":
            if params["name"] not in target:
                raise ProbeError(f"Property not found: {params['name']}", PROPERTY_NOT_FOUND)
            return {"meta": {}, "result": {"value": target[params["name"]]}}
        if method == "qt.models.data":
            return {"meta": {}, "result": {"rows": [{"cells": ["a"]}]}}
        return {"meta": {}, "result": {"ok": True}}


@pytest.fixture
def app() -> FakeApp:
    fake = FakeApp()
    fake.add(1, "QDialog", visible=True, windowTitle="Load")
    fake.add(2, "QLineEdit", text="")
    fake.add(3, "QPushButton", text="Open", enabled=True)
    fake.add(4, "QPushButton", text="Cancel", enabled=True)
    return fake


async def run(app: FakeApp, steps: list[dict], **kwargs: object) -> dict:
    with patch("qtpilot.server.get_probe", return_value=app):
        async with Client(create_server(mode="native")) as client:
            res = await client.call_tool("qtpilot_run_steps", {"steps": steps, **kwargs})
            return json.loads(res.content[0].text)


FIND_OPEN = {"find": {"className": "QPushButton", "properties": {"text": "Open"}}, "as": "open"}


class TestFlow:
    @pytest.mark.asyncio
    async def test_finds_acts_waits_and_reads_in_one_call(self, app: FakeApp) -> None:
        def close_on_click(method: str, params: dict) -> None:
            if method == "qt.ui.click":
                app.objects["#1"]["visible"] = False
                app.objects["#2"]["text"] = "loaded"

        app.on_call = close_on_click
        report = await run(app, [
            {"find": {"className": "QLineEdit"}, "as": "path"},
            {"do": "qt_ui_sendKeys", "objectId": "$path", "text": "C:/data/a.dat"},
            FIND_OPEN,
            {"do": "qt_ui_click", "objectId": "$open"},
            {"wait": {"gone": "#1"}, "timeout": 1},
            {"read": {"objectId": "$path", "property": "text"}, "as": "path text"},
        ])

        assert report["ok"] is True
        assert report["steps_run"] == 6
        assert app.actions() == [
            ("qt.ui.sendKeys", {"objectId": "#2", "text": "C:/data/a.dat"}),
            ("qt.ui.click", {"objectId": "#3"}),
        ]
        assert report["found"] == {"path": "Window/QLineEdit", "open": "Window/QPushButton"}
        assert report["results"] == [{"step": 6, "name": "path text", "value": "loaded"}]

    @pytest.mark.asyncio
    async def test_an_observing_tool_returns_its_result_and_an_action_does_not(self, app: FakeApp) -> None:
        report = await run(app, [
            {"do": "qt_ui_click", "objectId": "#3"},
            {"do": "qt_models_data", "objectId": "#1"},
        ])
        assert report["results"] == [
            {"step": 2, "tool": "qt_models_data", "value": {"rows": [{"cells": ["a"]}]}}
        ]

    @pytest.mark.asyncio
    async def test_names_are_replaced_inside_nested_arguments(self, app: FakeApp) -> None:
        await run(app, [
            {"find": {"className": "QDialog"}, "as": "dialog"},
            {"find": {"className": "QLineEdit", "root": "$dialog"}, "as": "path"},
        ])
        assert app.calls[-1][1]["root"] == "#1"

    @pytest.mark.asyncio
    async def test_a_doubled_dollar_is_typed_as_one(self, app: FakeApp) -> None:
        await run(app, [{"do": "qt_ui_sendKeys", "objectId": "#2", "text": "$$open"}])
        assert app.actions()[0][1]["text"] == "$open"


class TestFind:
    @pytest.mark.asyncio
    async def test_waits_for_an_object_that_appears_late(self, app: FakeApp) -> None:
        del app.objects["#3"]

        def appear(method: str, params: dict) -> None:
            if len(app.calls) == 3:
                app.add(3, "QPushButton", text="Open")

        app.on_call = appear
        report = await run(app, [{**FIND_OPEN, "timeout": 2}])
        assert report["ok"] is True

    @pytest.mark.asyncio
    async def test_two_matches_stop_the_run_and_are_listed(self, app: FakeApp) -> None:
        report = await run(app, [
            {"find": {"className": "QPushButton"}, "as": "b", "timeout": 0},
            {"do": "qt_ui_click", "objectId": "$b"},
        ])
        assert report["ok"] is False
        assert report["failed_step"]["step"] == 1
        assert "2 objects match" in report["failed_step"]["error"]
        assert report["failed_step"]["matches"] == ["Window/QPushButton", "Window/QPushButton"]
        assert app.actions() == []

    @pytest.mark.asyncio
    async def test_no_match_stops_the_run(self, app: FakeApp) -> None:
        report = await run(app, [{"find": {"className": "QSlider"}, "as": "s", "timeout": 0}])
        assert "no object matches" in report["failed_step"]["error"]


class TestWait:
    @pytest.mark.parametrize(
        "condition",
        [{"equals": "Load"}, {"notEquals": "x"}, {"contains": "oa"}],
        ids=["equals", "notEquals", "contains"],
    )
    @pytest.mark.asyncio
    async def test_a_condition_that_holds_passes(self, app: FakeApp, condition: dict) -> None:
        report = await run(app, [
            {"wait": {"objectId": "#1", "property": "windowTitle", **condition}, "timeout": 0}
        ])
        assert report["ok"] is True

    @pytest.mark.asyncio
    async def test_a_timeout_reports_the_last_value(self, app: FakeApp) -> None:
        report = await run(app, [
            {"wait": {"objectId": "#3", "property": "enabled", "equals": False}, "timeout": 0.2}
        ])
        assert report["failed_step"]["last_value"] is True

    @pytest.mark.asyncio
    async def test_true_is_not_one(self, app: FakeApp) -> None:
        report = await run(app, [
            {"wait": {"objectId": "#3", "property": "enabled", "equals": 1}, "timeout": 0}
        ])
        assert report["ok"] is False

    @pytest.mark.asyncio
    async def test_gone_accepts_a_destroyed_object_and_rejects_a_visible_one(self, app: FakeApp) -> None:
        assert (await run(app, [{"wait": {"gone": "#99"}, "timeout": 0}]))["ok"] is True
        assert (await run(app, [{"wait": {"gone": "#1"}, "timeout": 0}]))["ok"] is False

    @pytest.mark.asyncio
    async def test_a_missing_property_fails_at_once(self, app: FakeApp) -> None:
        report = await run(app, [
            {"wait": {"objectId": "#1", "property": "nope", "equals": 1}, "timeout": 30}
        ])
        assert "Property not found" in report["failed_step"]["error"]
        assert [p["name"] for _, p in app.calls if "name" in p].count("nope") == 1

    @pytest.mark.asyncio
    async def test_a_lost_connection_is_not_taken_for_gone(self, app: FakeApp) -> None:
        def drop(method: str, params: dict) -> None:
            raise ConnectionError("WebSocket closed")

        app.on_call = drop
        report = await run(app, [{"wait": {"gone": "#1"}, "timeout": 30}])
        assert report["ok"] is False
        assert "WebSocket closed" in report["failed_step"]["error"]


class TestFailure:
    @pytest.mark.asyncio
    async def test_a_failed_action_stops_and_keeps_what_was_read(self, app: FakeApp) -> None:
        report = await run(app, [
            {"read": {"objectId": "#1", "property": "windowTitle"}},
            {"do": "qt_ui_click", "objectId": "#77"},
            {"do": "qt_ui_click", "objectId": "#3"},
        ])
        assert report["ok"] is False
        assert report["steps_run"] == 1
        assert report["failed_step"]["step"] == 2
        assert "Object not found: #77" in report["failed_step"]["error"]
        assert report["results"][0]["value"] == "Load"
        assert [p["objectId"] for _, p in app.actions()] == ["#77"]

    @pytest.mark.asyncio
    async def test_a_failure_lists_the_open_dialogs(self, app: FakeApp) -> None:
        app.add(9, "QMessageBox", base="QDialog", visible=True, windowTitle="Info", text="1 file loaded")
        app.add(10, "QDialog", visible=False, windowTitle="Hidden")
        report = await run(app, [{"wait": {"gone": "#1"}, "timeout": 0}])
        assert report["failed_step"]["open_dialogs"] == [
            {"objectId": "Window/QDialog", "windowTitle": "Load"},
            {"objectId": "Window/QMessageBox", "windowTitle": "Info", "text": "1 file loaded"},
        ]

    @pytest.mark.asyncio
    async def test_the_overall_timeout_cuts_a_longer_wait(self, app: FakeApp) -> None:
        report = await run(app, [{"wait": {"gone": "#1"}, "timeout": 60}], timeout=0.2)
        assert report["ok"] is False


class TestValidation:
    @pytest.mark.parametrize(
        ("bad", "message"),
        [
            ({"do": "qt_ui_clik", "objectId": "#3"}, "unknown tool"),
            ({"do": "qtpilot_run_steps", "steps": []}, "unknown tool"),
            ({"do": ["qt_ui_click"]}, "unknown tool"),
            ({"do": "qt_ui_click", "objectID": "#3"}, "objectID"),
            ({"do": "qt_ui_click"}, "objectId"),
            ({"do": "qt_ui_click", "objectId": "$nobody"}, "$nobody"),
            ({"click": "#3"}, "exactly one of"),
            ({"do": "qt_ping", "read": {"objectId": "#1", "property": "x"}}, "exactly one of"),
            ({"find": {"className": "QDialog"}}, "'as'"),
            ({"find": {}, "as": "x"}, "find needs"),
            ({"find": {"class": "QDialog"}, "as": "x"}, "class"),
            ({"wait": {"objectId": "#1", "property": "x"}}, "exactly one of"),
            ({"wait": {"gone": "#1"}, "timeout": -1}, "timeout"),
            ({"read": {"objectId": "#1"}}, "property"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_bad_step_is_refused_before_anything_is_driven(
        self, app: FakeApp, bad: dict, message: str
    ) -> None:
        with pytest.raises(ToolError) as refused:
            await run(app, [{"do": "qt_ui_click", "objectId": "#3"}, bad])
        assert "step 2" in str(refused.value)
        assert message in str(refused.value)
        assert app.calls == []

    @pytest.mark.asyncio
    async def test_no_steps_is_refused(self, app: FakeApp) -> None:
        with pytest.raises(ToolError, match="at least one step"):
            await run(app, [])
