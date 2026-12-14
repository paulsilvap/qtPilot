"""Parse and run the steps of ``qtpilot_run_steps``.

Unlike replay, which sends recorded parameters literally and compares what comes back, a step
here may name an object it has yet to find, wait for a condition, and report a value.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from qtpilot.connection import ProbeConnection, ProbeError
from qtpilot.replay import MUTATING_METHODS, TOOL_TO_METHOD
from qtpilot.result import Err, Ok, Result

DEFAULT_FIND_TIMEOUT_S = 5.0
DEFAULT_WAIT_TIMEOUT_S = 10.0
POLL_INTERVAL_S = 0.1
MAX_LISTED_MATCHES = 10
DIALOG_LOOKUP_TIMEOUT_S = 2.0

_OBJECT_NOT_FOUND = -32001
_PROPERTY_NOT_FOUND = -32010

_KINDS = ("do", "find", "wait", "read")
_FIND_KEYS = frozenset({"objectName", "objectNamePattern", "className", "properties", "root"})
_CONDITIONS = ("equals", "notEquals", "contains")
_REFERENCE = re.compile(r"\$([A-Za-z_]\w*)")

CallTool = Callable[[str, dict[str, Any]], Awaitable[object]]


@dataclass(frozen=True, slots=True)
class Do:
    """Call a qtPilot tool."""

    tool: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Find:
    """Find exactly one object and keep it under a name."""

    criteria: dict[str, Any]
    name: str
    timeout: float


@dataclass(frozen=True, slots=True)
class WaitProperty:
    """Wait until a property meets a condition."""

    object_id: str
    property: str
    condition: str
    expected: object
    timeout: float


@dataclass(frozen=True, slots=True)
class WaitGone:
    """Wait until an object is destroyed or hidden."""

    object_id: str
    timeout: float


@dataclass(frozen=True, slots=True)
class Read:
    """Report a property's value."""

    object_id: str
    property: str
    label: str


Step = Do | Find | WaitProperty | WaitGone | Read


class StepFailed(Exception):
    """A step that did not succeed, with whatever explains it."""

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.details = details


@dataclass(slots=True)
class _Run:
    """What a run has established so far."""

    handles: dict[str, str] = field(default_factory=dict)
    found: dict[str, str] = field(default_factory=dict)
    results: list[dict[str, object]] = field(default_factory=list)


def references(value: object) -> set[str]:
    """Every ``$name`` used anywhere in ``value``."""
    if isinstance(value, str):
        match = _REFERENCE.fullmatch(value)
        return {match[1]} if match else set()
    if isinstance(value, Mapping):
        return set().union(*(references(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(references(v) for v in value))
    return set()


def _fill_in(value: Any, handles: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        if match := _REFERENCE.fullmatch(value):
            return handles[match[1]]
        return value[1:] if value.startswith("$$") else value
    if isinstance(value, Mapping):
        return {k: _fill_in(v, handles) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill_in(v, handles) for v in value]
    return value


def _unknown_keys(raw: Mapping[str, Any], allowed: set[str] | frozenset[str], where: str) -> str | None:
    extra = sorted(set(raw) - allowed)
    return f"{where} does not take {', '.join(extra)}; allowed: {', '.join(sorted(allowed))}" if extra else None


def _timeout_of(raw: Mapping[str, Any], default: float) -> Result[float, str]:
    value = raw.get("timeout", default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
        return Err("timeout must be zero or more seconds")
    return Ok(float(value))


def _parse_do(raw: Mapping[str, Any], schemas: Mapping[str, Mapping[str, Any]]) -> Result[Step, str]:
    tool = raw["do"]
    if not isinstance(tool, str) or tool not in schemas:
        return Err(f"unknown tool {tool!r}; 'do' takes a qt_*, cu_* or chr_* tool name")
    schema = schemas[tool]
    arguments = {k: v for k, v in raw.items() if k != "do"}
    if problem := _unknown_keys(arguments, set(schema.get("properties", {})), tool):
        return Err(problem)
    if missing := sorted(set(schema.get("required", ())) - set(arguments)):
        return Err(f"{tool} needs {', '.join(missing)}")
    return Ok(Do(tool, arguments))


def _parse_find(raw: Mapping[str, Any]) -> Result[Step, str]:
    criteria, name = raw["find"], raw.get("as")
    if problem := _unknown_keys(raw, {"find", "as", "timeout"}, "a find step"):
        return Err(problem)
    if not isinstance(criteria, Mapping) or not set(criteria) - {"root"}:
        return Err("find needs at least one of objectName, objectNamePattern, className, properties")
    if problem := _unknown_keys(criteria, _FIND_KEYS, "find"):
        return Err(problem)
    if not isinstance(name, str) or not _REFERENCE.fullmatch(f"${name}"):
        return Err("find needs 'as', a name of letters, digits and _ that later steps use as $name")
    return _timeout_of(raw, DEFAULT_FIND_TIMEOUT_S).map(lambda t: Find(dict(criteria), name, t))


def _parse_wait(raw: Mapping[str, Any]) -> Result[Step, str]:
    what = raw["wait"]
    if problem := _unknown_keys(raw, {"wait", "timeout"}, "a wait step"):
        return Err(problem)
    if not isinstance(what, Mapping):
        return Err("wait takes an object")
    timeout = _timeout_of(raw, DEFAULT_WAIT_TIMEOUT_S)
    if "gone" in what:
        if problem := _unknown_keys(what, {"gone"}, "wait with gone"):
            return Err(problem)
        return timeout.map(lambda t: WaitGone(str(what["gone"]), t))
    if problem := _unknown_keys(what, {"objectId", "property", *_CONDITIONS}, "wait"):
        return Err(problem)
    chosen = [c for c in _CONDITIONS if c in what]
    if "objectId" not in what or "property" not in what or len(chosen) != 1:
        return Err(f"wait needs gone, or objectId, property and exactly one of {', '.join(_CONDITIONS)}")
    return timeout.map(
        lambda t: WaitProperty(what["objectId"], what["property"], chosen[0], what[chosen[0]], t)
    )


def _parse_read(raw: Mapping[str, Any]) -> Result[Step, str]:
    what = raw["read"]
    if problem := _unknown_keys(raw, {"read", "as"}, "a read step"):
        return Err(problem)
    if not isinstance(what, Mapping) or set(what) != {"objectId", "property"}:
        return Err("read needs objectId and property, and nothing else")
    return Ok(Read(what["objectId"], what["property"], str(raw.get("as", what["property"]))))


def parse_steps(
    raw_steps: Sequence[Mapping[str, Any]], schemas: Mapping[str, Mapping[str, Any]]
) -> Result[list[Step], str]:
    """Check every step before any of them runs.

    :param schemas: Input schema of each tool a ``do`` step may call, by tool name.
    """
    if not raw_steps:
        return Err("Pass at least one step")
    steps: list[Step] = []
    names: set[str] = set()
    for number, raw in enumerate(raw_steps, start=1):
        kinds = [k for k in _KINDS if k in raw]
        if len(kinds) != 1:
            return Err(f"step {number}: needs exactly one of {', '.join(_KINDS)}")
        if undefined := sorted(references(dict(raw)) - names):
            return Err(f"step {number}: ${undefined[0]} was not found by an earlier step")
        match kinds[0]:
            case "do":
                parsed = _parse_do(raw, schemas)
            case "find":
                parsed = _parse_find(raw)
            case "wait":
                parsed = _parse_wait(raw)
            case _:
                parsed = _parse_read(raw)
        if parsed.is_err():
            return Err(f"step {number}: {parsed.unwrap_err()}")
        step = parsed.unwrap()
        if isinstance(step, Find):
            names.add(step.name)
        steps.append(step)
    return Ok(steps)


def _inner(reply: object) -> Any:
    """The result inside the probe's ``{"meta", "result"}`` envelope."""
    if isinstance(reply, Mapping) and "meta" in reply and "result" in reply:
        return reply["result"]
    return reply


def _same(left: object, right: object) -> bool:
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def _holds(step: WaitProperty, value: object, expected: object) -> bool:
    match step.condition:
        case "equals":
            return _same(value, expected)
        case "notEquals":
            return not _same(value, expected)
        case _:
            return str(expected) in str(value)


async def _read_property(probe: ProbeConnection, object_id: str, name: str) -> object:
    return _inner(await probe.call("qt.properties.get", {"objectId": object_id, "name": name}))["value"]


async def _find(probe: ProbeConnection, step: Find, run: _Run, deadline: float) -> None:
    params = {**_fill_in(step.criteria, run.handles), "limit": MAX_LISTED_MATCHES}
    while True:
        missing_root = ""
        try:
            matches = _inner(await probe.call("qt.objects.search", params))["objects"]
        except ProbeError as exc:
            if exc.code != _OBJECT_NOT_FOUND:
                raise
            matches, missing_root = [], f" ({exc})"
        if len(matches) == 1:
            run.handles[step.name] = f"#{matches[0]['numericId']}"
            run.found[step.name] = matches[0]["objectId"]
            return
        if time.monotonic() >= deadline:
            break
        await asyncio.sleep(POLL_INTERVAL_S)
    if not matches:
        raise StepFailed(f"no object matches {step.criteria}{missing_root}")
    count = f"{len(matches)} or more" if len(matches) == MAX_LISTED_MATCHES else str(len(matches))
    raise StepFailed(
        f"{count} objects match {step.criteria}; narrow it with root or properties",
        matches=[m["objectId"] for m in matches],
    )


async def _wait_property(probe: ProbeConnection, step: WaitProperty, run: _Run, deadline: float) -> None:
    object_id = _fill_in(step.object_id, run.handles)
    expected = _fill_in(step.expected, run.handles)
    while True:
        try:
            value = await _read_property(probe, object_id, step.property)
            if _holds(step, value, expected):
                return
        except ProbeError as exc:
            if exc.code != _OBJECT_NOT_FOUND:
                raise
            value = str(exc)
        if time.monotonic() >= deadline:
            raise StepFailed(
                f"timed out waiting for {step.property} {step.condition} {expected!r}", last_value=value
            )
        await asyncio.sleep(POLL_INTERVAL_S)


async def _wait_gone(probe: ProbeConnection, step: WaitGone, run: _Run, deadline: float) -> None:
    object_id = _fill_in(step.object_id, run.handles)
    while True:
        try:
            if await _read_property(probe, object_id, "visible") is False:
                return
        except ProbeError as exc:
            if exc.code == _OBJECT_NOT_FOUND:
                return
            if exc.code != _PROPERTY_NOT_FOUND:
                raise
        if time.monotonic() >= deadline:
            raise StepFailed(f"timed out waiting for {step.object_id} to close")
        await asyncio.sleep(POLL_INTERVAL_S)


async def _open_dialogs(probe: ProbeConnection) -> list[dict[str, object]]:
    """Visible dialogs with their texts: the usual reason a step did not get through."""
    dialogs: list[dict[str, object]] = []
    try:
        found = _inner(await probe.call(
            "qt.objects.search",
            {"className": "QDialog", "properties": {"visible": True}, "limit": MAX_LISTED_MATCHES},
            timeout=DIALOG_LOOKUP_TIMEOUT_S,
        ))["objects"]
        for item in found:
            dialog: dict[str, object] = {"objectId": item["objectId"]}
            for name in ("windowTitle", "text"):
                try:
                    value = await _read_property(probe, f"#{item['numericId']}", name)
                except ProbeError:
                    continue
                if value:
                    dialog[name] = value
            dialogs.append(dialog)
    except (ProbeError, OSError):
        pass  # only a hint: the step's own error is what must be reported
    return dialogs


def _reports_result(step: Do) -> bool:
    method = TOOL_TO_METHOD.get(step.tool)
    if method == "qt.methods.invoke":
        return not step.arguments.get("deferred", False)
    return method not in MUTATING_METHODS


async def _run_one(
    number: int, step: Step, run: _Run, probe: ProbeConnection, call_tool: CallTool, limit: float
) -> None:
    match step:
        case Do():
            reply = await call_tool(step.tool, _fill_in(step.arguments, run.handles))
            if _reports_result(step):
                run.results.append({"step": number, "tool": step.tool, "value": _inner(reply)})
        case Read():
            value = await _read_property(probe, _fill_in(step.object_id, run.handles), step.property)
            run.results.append({"step": number, "name": step.label, "value": value})
        case Find():
            await _find(probe, step, run, min(limit, time.monotonic() + step.timeout))
        case WaitProperty():
            await _wait_property(probe, step, run, min(limit, time.monotonic() + step.timeout))
        case WaitGone():
            await _wait_gone(probe, step, run, min(limit, time.monotonic() + step.timeout))


async def run_steps(
    steps: Sequence[Step], probe: ProbeConnection, call_tool: CallTool, timeout: float
) -> dict[str, object]:
    """Run the steps in order, stopping at the first that fails.

    The failure is reported rather than raised, so that values already read are not lost.
    """
    run = _Run()
    limit = time.monotonic() + timeout
    failure: dict[str, object] | None = None
    done = 0
    for number, step in enumerate(steps, start=1):
        try:
            if time.monotonic() >= limit:
                raise StepFailed(f"the overall timeout of {timeout:g}s passed before this step")
            await _run_one(number, step, run, probe, call_tool, limit)
        except StepFailed as exc:
            failure = {"step": number, "error": str(exc), **exc.details}
            break
        except Exception as exc:  # noqa: BLE001 - whatever a tool raises ends the run and is reported
            failure = {"step": number, "error": str(exc) or type(exc).__name__}
            break
        done += 1
    report: dict[str, object] = {"ok": failure is None, "steps_run": done}
    if failure:
        if dialogs := await _open_dialogs(probe):
            failure["open_dialogs"] = dialogs
        report["failed_step"] = failure
    return {**report, "found": run.found, "results": run.results}
