"""Stage-3 tests for Python SDK (`OFAClient`, `LocalOFA`), CLI (`ofa`), demo route, and MCP server (`ofa-mcp`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_one import server
from system_one.cli import main as cli_main
from system_one.client import LocalOFA, OFAClient, encode_image
from system_one.mcp_server import OFAMcpServer
from system_one.model import SystemOneModel
from system_one.multimodal import MultimodalBridge, TinyAudioEncoder, TinyVisionEncoder, VideoTemporalPooler


def test_ofa_client_and_demo_route() -> None:
    tc = TestClient(server.app)
    r_demo = tc.get("/demo")
    assert r_demo.status_code == 200
    assert "One For All" in r_demo.text

    with OFAClient(client=tc) as c:
        h = c.health()
        assert h["ok"] is True and h["brand"] == "one-for-all" and h["output_tokens"] == 0
        dec = c.decide("Which team?", state="Refund invoice #44", options=["billing", "docs"])
        assert dec["answer"] in ("billing", "docs") and dec["output_tokens"] == 0
        sp = c.span_ops("Contact bob@example.org for billing help.")
        assert sp["output_tokens"] == 0
        ex = c.extract("Amount is $50.", {"amount": {"kind": "number", "instructions": "Total amount"}})
        assert ex["output_tokens"] == 0
        al = c.align(["A"], ["B"], threshold=0.0)
        assert al["output_tokens"] == 0
        dl = c.delta(["A"], ["B"])
        assert dl["output_tokens"] == 0
        cl = c.cluster(["A", "B"])
        assert cl["output_tokens"] == 0
        gr = c.graph(["Step 1", "Step 2"])
        assert gr["output_tokens"] == 0
        em = c.embed(["hello", "world"])
        assert em["output_tokens"] == 0 and len(em["embeddings"]) == 2
        pp = c.pipe([
            {"id": "clean", "kind": "span_ops", "params": {"text": "Urgent outage"}},
            {"id": "dec", "kind": "decide", "params": {"state": "$steps.clean.sanitized_text", "question": "Outage?", "kind": "noul"}},
        ])
        assert pp["total_output_tokens"] == 0


def test_local_ofa_and_media_helpers() -> None:
    m = SystemOneModel(backbone_kind="tiny", hidden_size=64, proj_dim=32)
    m.vision_encoder = TinyVisionEncoder(out_dim=64)
    m.video_pooler = VideoTemporalPooler(dim=64, num_heads=4)
    m.audio_encoder = TinyAudioEncoder(out_dim=64, d_model=32)
    m.mm_bridge = MultimodalBridge(hidden_size=64)
    local = LocalOFA(m)
    assert local.health()["modalities"] == ["text", "image", "video", "audio"]
    img_item = encode_image(b"\x89PNG\r\n\x1a\n")
    assert img_item["type"] == "image" and img_item["data"].startswith("data:image/png;base64,")
    assert local.decide("Route?", state="503 outage", options=["infra", "sales"])["output_tokens"] == 0
    assert local.embed(["hello"])["dim"] == 64


def test_mcp_server_jsonrpc_protocol_and_stdio() -> None:
    m = SystemOneModel(backbone_kind="tiny", hidden_size=64, proj_dim=32)
    srv = OFAMcpServer(backend=LocalOFA(m))

    init_resp = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "one-for-all"

    notif = srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif is None

    list_resp = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]  # type: ignore[index]
    assert "ofa_decide" in tool_names and "ofa_span_ops" in tool_names and "ofa_embed" in tool_names

    call_resp = srv.handle_message({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "ofa_decide",
            "arguments": {"question": "Urgent?", "state": "Server down", "kind": "noul"},
        },
    })
    assert call_resp is not None and call_resp["result"]["isError"] is False
    parsed = json.loads(call_resp["result"]["content"][0]["text"])
    assert parsed["answer"] in ("false", "true") and parsed["output_tokens"] == 0

    # End-to-end stdio subprocess check
    reqs = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 11, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {
            "name": "ofa_span_ops",
            "arguments": {"text": "Hello world"},
        }}),
    ]) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "system_one.mcp_server"],
        input=reqs,
        text=True,
        capture_output=True,
        cwd=str(ROOT),
        check=True,
    )
    lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(lines) == 3 and lines[0]["id"] == 10 and lines[1]["id"] == 11 and lines[2]["id"] == 12


def test_cli_smoke(capsys) -> None:
    try:
        cli_main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    captured = capsys.readouterr()
    assert "serve" in captured.out and "decide" in captured.out and "span-ops" in captured.out


def test_api_key_auth_and_root_redirect(monkeypatch) -> None:
    monkeypatch.setenv("OFA_API_KEY", "test-secret-key-123")
    monkeypatch.delenv("OFA_API_KEYS", raising=False)
    tc = TestClient(server.app)

    assert tc.get("/health").status_code == 200
    assert tc.get("/demo").status_code == 200
    r_root = tc.get("/", follow_redirects=False)
    assert r_root.status_code in (302, 307) and r_root.headers["location"] == "/demo"

    payload = {"state": "db cpu 99%", "question": "queue?", "kind": "choice", "options": ["infra", "billing"]}
    assert tc.post("/v1/decide", json=payload).status_code == 401
    assert tc.post("/v1/decide", json=payload, headers={"Authorization": "Bearer wrong-key"}).status_code == 401
    assert tc.post("/v1/decide", json=payload, headers={"X-API-Key": "wrong-key"}).status_code == 401

    r_bearer = tc.post("/v1/decide", json=payload, headers={"Authorization": "Bearer test-secret-key-123"})
    assert r_bearer.status_code == 200 and r_bearer.json()["output_tokens"] == 0

    r_header = tc.post("/v1/decide", json=payload, headers={"X-API-Key": "test-secret-key-123"})
    assert r_header.status_code == 200 and r_header.json()["output_tokens"] == 0


def test_decide_accepts_over_32_options() -> None:
    from system_one.schemas import DecideRequest

    opts = [f"opt-{i}" for i in range(48)]
    req = DecideRequest(state="pick a color", question="Which color?", kind="choice", options=opts)
    assert len(req.options or []) == 48


def test_demo_routes_and_sqlite_api_keys(monkeypatch, tmp_path) -> None:
    db_file = tmp_path / "keys.db"
    monkeypatch.setenv("OFA_API_KEY", "static-admin-key")
    monkeypatch.setenv("OFA_KEYS_DB", str(db_file))
    monkeypatch.setenv("OFA_DEMO_API_ENABLED", "1")
    monkeypatch.setenv("OFA_DEMO_RPM", "10")
    monkeypatch.delenv("OFA_API_KEYS", raising=False)

    tc = TestClient(server.app)
    payload = {"state": "db cpu 99%", "question": "queue?", "kind": "choice", "options": ["infra", "billing"]}

    # Keyless /demo/v1/decide works even while /v1/decide requires auth
    assert tc.post("/v1/decide", json=payload).status_code == 401
    r_demo = tc.post("/demo/v1/decide", json=payload)
    assert r_demo.status_code == 200 and r_demo.json()["output_tokens"] == 0

    # SQLite self-serve key create -> auth 200 -> quota 429 -> revoke 401
    store = server._get_key_store()
    assert store is not None
    created = store.create_key("acct_1", "dev@example.com", "cli", daily_limit=1)
    user_key = created["api_key"]
    assert user_key.startswith("ofa_usr_")
    assert len(store.list_keys("acct_1")) == 1

    r_ok = tc.post("/v1/decide", json=payload, headers={"Authorization": f"Bearer {user_key}"})
    assert r_ok.status_code == 200 and r_ok.json()["output_tokens"] == 0
    assert tc.post("/v1/decide", json=payload, headers={"Authorization": f"Bearer {user_key}"}).status_code == 429

    assert store.revoke_key("acct_1", created["id"]) is True
    assert tc.post("/v1/decide", json=payload, headers={"Authorization": f"Bearer {user_key}"}).status_code == 401
    assert store.list_keys("acct_1") == []

    # Config endpoint reports status safely
    cfg = tc.get("/v1/keys/config").json()
    assert cfg["demo_enabled"] is True


def test_seo_assets_and_optional_analytics(monkeypatch) -> None:
    monkeypatch.setenv("OFA_PUBLIC_URL", "https://ofa.example.test")
    monkeypatch.delenv("OFA_POSTHOG_KEY", raising=False)
    tc = TestClient(server.app)

    r_demo = tc.get("/demo")
    assert r_demo.status_code == 200
    assert tc.head("/demo").status_code == 200
    assert tc.head("/", follow_redirects=False).status_code == 307
    assert "og:image" in r_demo.text
    assert "https://ofa.example.test/og.png" in r_demo.text
    assert "https://github.com/voidless-03/one-for-all" in r_demo.text
    assert "posthog.init" not in r_demo.text

    for path in ("/robots.txt", "/sitemap.xml", "/favicon.ico", "/favicon.svg", "/og.png"):
        r = tc.get(path)
        assert r.status_code == 200, f"{path} returned {r.status_code}"
    assert "https://ofa.example.test/sitemap.xml" in tc.get("/robots.txt").text
    assert "https://ofa.example.test/demo" in tc.get("/sitemap.xml").text

    monkeypatch.setenv("OFA_POSTHOG_KEY", "phc_unit_test_dummy")
    monkeypatch.setenv("OFA_POSTHOG_HOST", "https://us.i.posthog.com")
    r_tracked = tc.get("/demo")
    assert r_tracked.status_code == 200
    assert "posthog.init" in r_tracked.text
