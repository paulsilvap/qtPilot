"""Batch tool -- find, act, wait and read in one call."""

from __future__ import annotations

import json
from typing import Any

from fastmcp import Context, FastMCP

from qtpilot import _mcp_compat as mcp_compat

MAX_RUN_S = 600.0


async def _call_tool(mcp: FastMCP, name: str, arguments: dict[str, Any]) -> object:
    """Call a registered tool and return its plain result."""
    tool = await mcp_compat.find_tool(mcp, name)
    reply = await tool.run(arguments)
    if reply.structured_content is not None:
        return reply.structured_content
    text = "".join(getattr(block, "text", "") for block in reply.content)
    try:
        return json.loads(text)
    except ValueError:
        return text


def register_step_tools(mcp: FastMCP) -> None:
    """Register the batch tool on the MCP server."""

    @mcp.tool
    async def qtpilot_run_steps(steps: list[dict], timeout: float = 120.0, ctx: Context = None) -> dict:
        """Run several steps in one call: find objects, act on them, wait, read values.

        Prefer this over separate calls whenever the next steps are already known.
        Every step is checked before the first one runs. The run stops at the first
        step that fails and reports it, with any open dialogs and everything read so far.

        Each step is one of:
        - {"find": {className, objectName, objectNamePattern, properties, root}, "as": "ok"}
          Finds exactly one object, retrying for "timeout" seconds (default 5). Later
          steps use it as "$ok". None or several matches fail the step.
        - {"do": "<qt_*, cu_* or chr_* tool>", ...that tool's own arguments}
          Results of reading tools are returned; results of actions are not.
        - {"wait": {"objectId", "property", and one of equals, notEquals, contains}}
          or {"wait": {"gone": "$dialog"}} (destroyed or hidden). "timeout" defaults to 10.
        - {"read": {"objectId", "property"}, "as": "label"}

        A string that really starts with "$" is written "$$".

        Args:
            steps: The steps, in order.
            timeout: Limit in seconds for the whole run (at most 600).

        Example: qtpilot_run_steps(steps=[
            {"find": {"className": "QPushButton", "properties": {"text": "Open"}}, "as": "open"},
            {"do": "qt_ui_click", "objectId": "$open"},
            {"wait": {"gone": "$open"}},
            {"read": {"objectId": "MainWindow", "property": "windowTitle"}}])
        """
        from qtpilot.replay import TOOL_TO_METHOD
        from qtpilot.server import require_probe
        from qtpilot.step_runner import parse_steps, run_steps

        if not 0 < timeout <= MAX_RUN_S:
            raise ValueError(f"timeout must be more than 0 and at most {MAX_RUN_S:g} seconds")

        schemas: dict[str, dict[str, Any]] = {}
        for name in {str(step.get("do")) for step in steps} & set(TOOL_TO_METHOD):
            tool = await mcp_compat.find_tool(mcp, name)
            if tool is not None:
                schemas[name] = tool.parameters
        parsed = parse_steps(steps, schemas)
        if parsed.is_err():
            raise ValueError(parsed.unwrap_err())

        async def call_tool(name: str, arguments: dict[str, Any]) -> object:
            return await _call_tool(mcp, name, arguments)

        return await run_steps(parsed.unwrap(), require_probe(), call_tool, timeout)
