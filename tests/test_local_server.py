"""Integration tests for the local stdlib HTTP API (/v1/health, /v1/process, /v1/costs, CORS)."""

from __future__ import annotations

import base64
from pathlib import Path
import threading

import httpx

from src.api.local_server import create_server


def test_local_http_server_process_updates_costs_and_blocks_key_exposure(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKeyShouldNotLeak")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("LATEX_ENGINE", "none")
    cost_db = tmp_path / "costs.sqlite"
    kb_db = tmp_path / "missing_kb.sqlite"

    server = create_server("127.0.0.1", 0, kb_path=kb_db, cost_db_path=cost_db)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    try:
        with httpx.Client(base_url=base_url, timeout=10.0, trust_env=False) as client:
            # Static UI root & allowlisted assets
            root_page = client.get("/")
            assert root_page.status_code == 200
            assert "text/html" in root_page.headers.get("Content-Type", "")
            assert 'id="solveBtn"' in root_page.text
            assert 'id="settingsDrawer"' in root_page.text

            js_asset = client.get("/app.js")
            assert js_asset.status_code == 200

            css_asset = client.get("/styles.css")
            assert css_asset.status_code == 200

            blocked = client.get("/cli/main.py")
            assert blocked.status_code == 404

            # Preflight CORS
            opt = client.options("/v1/process")
            assert opt.status_code == 204
            assert opt.headers.get("Access-Control-Allow-Origin") == "*"

            # Health check never leaks API keys and reports discovered providers
            health = client.get("/v1/health")
            assert health.status_code == 200
            assert "AIzaFakeKeyShouldNotLeak" not in health.text
            health_json = health.json()
            assert health_json["status"] == "ok"
            assert health_json["service"] == "study-solver"
            assert isinstance(health_json["auto_chain"], list)
            assert "mock" in health_json["auto_chain"]
            assert any(p["id"] == "gemini:gemini-3.5-flash-lite" for p in health_json["available_providers"])
            assert not any(p["id"].startswith("groq:") for p in health_json["available_providers"])

            # Process document in Base64 with PDF output
            b64_doc = base64.b64encode(b"Calcule a derivada de f(x) = 3*x^4 em x = 2.").decode("ascii")
            proc = client.post(
                "/v1/process",
                json={
                    "filename": "questao.md",
                    "content_base64": b64_doc,
                    "provider": "mock",
                    "output_format": "pdf",
                },
            )
            assert proc.status_code == 200
            body = proc.json()
            assert body["solved_items"][0]["answer_value"] == 96.0
            assert body["generated_document"]["format"] == "pdf"

            # Costs endpoint reflects call in real time
            costs = client.get("/v1/costs")
            assert costs.status_code == 200
            snap = costs.json()
            assert snap["totals"]["total_calls"] == 1
            assert snap["by_model"][0]["model"] == "mock-physics-math-v2"

            # Reject invalid payload cleanly with CORS headers
            bad = client.post("/v1/process", json={"filename": "../secret.md", "content_base64": "abc"})
            assert bad.status_code == 400
            assert bad.headers.get("Access-Control-Allow-Origin") == "*"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
