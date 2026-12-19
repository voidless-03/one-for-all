"""Zero-dependency stdio JSON-RPC 2.0 MCP server (`ofa-mcp`) exposing all One For All heads."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from system_one.client import LocalOFA, OFAClient
from system_one.model import SystemOneModel

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "one-for-all", "version": "0.5.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "ofa_decide",
        "description": "Calibrated zero-output-token decision (`noul` yes/no, `choice`, or `score` 0-5) over text, image, video, or audio.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "state": {"type": "string", "default": ""},
                "media": {"type": "object"},
                "kind": {"type": "string", "enum": ["noul", "choice", "score"], "default": "choice"},
                "options": {"type": "array"},
                "domain": {"type": "string"},
                "escalate_below": {"type": "number", "default": 0.7},
            },
            "required": ["question"],
        },
    },
    {
        "name": "ofa_extract",
        "description": "Zero-hallucination nullable schema extraction (`text`, `number`, `list`, `estimate` quantiles).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "state": {"type": "string"},
                "schema": {"type": "object"},
                "null_threshold": {"type": "number", "default": 0.5},
            },
            "required": ["state", "schema"],
        },
    },
    {
        "name": "ofa_span_ops",
        "description": "Surgical zero-hallucination PII redaction, prompt injection stripping, boilerplate removal, and chunk splitting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "threshold": {"type": "number", "default": 0.5},
                "apply_patch": {"type": "boolean", "default": True},
                "redaction_mask": {"type": "string", "default": "[REDACTED]"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "ofa_align",
        "description": "Global set-to-set bipartite/many-to-one matching across text, images, video, or audio.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "left": {"type": "array"},
                "right": {"type": "array"},
                "mode": {"type": "string", "enum": ["one_to_one", "many_to_one", "one_to_many"], "default": "one_to_one"},
                "threshold": {"type": "number", "default": 0.5},
                "return_matrix": {"type": "boolean", "default": False},
            },
            "required": ["left", "right"],
        },
    },
    {
        "name": "ofa_delta",
        "description": "Semantic diff & contradiction detection between before/after text clauses, images, or video frames.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "before": {"type": "array"},
                "after": {"type": "array"},
                "threshold": {"type": "number", "default": 0.5},
            },
            "required": ["before", "after"],
        },
    },
    {
        "name": "ofa_cluster",
        "description": "Cross-item semantic clustering & deduplication across text, image, video, or audio.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {"type": "array"},
                "threshold": {"type": "number", "default": 0.6},
            },
            "required": ["items"],
        },
    },
    {
        "name": "ofa_graph",
        "description": "Directed causal/temporal/dependency DAG inference with cycle breaking and topological ordering.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {"type": "array"},
                "threshold": {"type": "number", "default": 0.55},
                "enforce_dag": {"type": "boolean", "default": True},
            },
            "required": ["items"],
        },
    },
    {
        "name": "ofa_embed",
        "description": "Embed mixed text, image, video, and audio items into the shared 768-d aligned OFA space.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {"type": "array"},
                "normalize": {"type": "boolean", "default": True},
            },
            "required": ["items"],
        },
    },
    {
        "name": "ofa_pipe",
        "description": "Compose multiple OFA heads in one deterministic pipeline with `$steps.*` references and escalation tracking.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "steps": {"type": "array"},
            },
            "required": ["steps"],
        },
    },
]


class OFAMcpServer:
    def __init__(self, backend: OFAClient | LocalOFA | None = None):
        self._backend = backend

    def _get_backend(self) -> OFAClient | LocalOFA:
        if self._backend is not None:
            return self._backend
        url = os.getenv("OFA_URL", "").strip()
        if url:
            self._backend = OFAClient(base_url=url, api_key=os.getenv("OFA_API_KEY") or None)
            return self._backend
        bundle = os.getenv("S1_ONNX_BUNDLE", "").strip()
        if bundle and Path(bundle).is_dir():
            self._backend = LocalOFA.from_bundles(
                bundle,
                vision_dir=os.getenv("S1_VISION_BUNDLE") or None,
                audio_dir=os.getenv("S1_AUDIO_BUNDLE") or None,
                threads=int(os.getenv("S1_ONNX_THREADS", "2")),
            )
            return self._backend
        self._backend = LocalOFA(SystemOneModel(backbone_kind="tiny", model_name="ofa-tiny"))
        return self._backend

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        b = self._get_backend()
        dispatch = {
            "ofa_decide": lambda a: b.decide(**a),
            "ofa_extract": lambda a: b.extract(**a),
            "ofa_span_ops": lambda a: b.span_ops(**a),
            "ofa_align": lambda a: b.align(**a),
            "ofa_delta": lambda a: b.delta(**a),
            "ofa_cluster": lambda a: b.cluster(**a),
            "ofa_graph": lambda a: b.graph(**a),
            "ofa_embed": lambda a: b.embed(**a),
            "ofa_pipe": lambda a: b.pipe(**a),
        }
        if name not in dispatch:
            raise ValueError(f"Unknown tool: {name}")
        return dispatch[name](args)

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no id and expect no reply
        if msg_id is None:
            return None

        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": SERVER_INFO,
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
            if method == "tools/call":
                name = str(params.get("name", ""))
                args = dict(params.get("arguments") or {})
                result = self.call_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result)}],
                        "isError": False,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def serve_stdio(self) -> int:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        return 0


def main() -> int:
    return OFAMcpServer().serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
