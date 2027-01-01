"""Controlled Local MCP (Model Context Protocol) JSON-RPC 2.0 Server & Handler.

Supports:
- `initialize`: advertises server capabilities and safe protocol metadata
- `tools/list`: tool discovery with explicit descriptions & JSON schemas
- `tools/call`: validated arguments, allow-list enforcement, RBAC permission check, timeout & error envelope

Can run over HTTP (`/api/v1/platform/mcp`) OR over stdio (`python -m services.platform_ops.mcp_server`).
"""
from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Dict

from services.labs_service.module4_lab import SAFE_TOOL_ALLOWLIST, execute_safe_tool
from services.platform_ops.reliability import is_kill_switch_active
from services.shared.config import get_settings

MCP_TOOLS_CATALOG = [
    {
        "name": name,
        "description": spec["description"],
        "allowed_roles": spec["allowed_roles"],
        "inputSchema": {
            "type": "object",
            "properties": {k: {"type": "string", "description": v} for k, v in spec["args_schema"].items()},
            "additionalProperties": False,
        },
    }
    for name, spec in SAFE_TOOL_ALLOWLIST.items()
]


async def handle_mcp_request(payload: Dict[str, Any], user_role: str = "student") -> Dict[str, Any]:
    """Process a single MCP JSON-RPC 2.0 request strictly against allow-listed safe tools."""
    req_id = payload.get("id", 1)
    method = str(payload.get("method", ""))
    params = payload.get("params") or {}

    if payload.get("jsonrpc") != "2.0":
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": "Invalid JSON-RPC version; expected '2.0'."}}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "voicemate-ai-safe-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {"listChanged": False}},
            },
        }

    if method == "tools/list":
        visible = [t for t in MCP_TOOLS_CATALOG if user_role in t["allowed_roles"]]
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": visible}}

    if method == "tools/call":
        if is_kill_switch_active():
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32001, "message": "Emergency kill switch is active; tool execution is paused."},
            }
        tool_name = str(params.get("name", "")).strip()
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Tool arguments must be a JSON object."}}

        timeout_s = float(get_settings().MCP_TIMEOUT_SECONDS)
        res = await execute_safe_tool(tool_name, args, user_role=user_role, timeout_sec=timeout_s)
        if not res["ok"]:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": str(res["error"])}],
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(res["result"], ensure_ascii=False)}],
            },
        }

    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method '{method}' not found."}}


async def _stdio_loop() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = await handle_mcp_request(req, user_role="student")
        except Exception as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    asyncio.run(_stdio_loop())
