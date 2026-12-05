"""scripts/deploy_smoke.py: reads MCP replies in both transports, finds the
bearer token without printing it, and runs its free checks against the real
app (in-process, no network, no model calls)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("deploy_smoke", ROOT / "scripts" / "deploy_smoke.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)


def _resp(body: str, ctype: str) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": ctype}, content=body.encode("utf-8"))


def test_reads_an_event_stream_reply():
    body = 'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"qa_ask"}]}}\n\n'
    assert smoke.sse_or_json(_resp(body, "text/event-stream"))["result"]["tools"][0]["name"] == "qa_ask"


def test_reads_a_plain_json_reply():
    assert smoke.sse_or_json(_resp('{"result": {"ok": true}}', "application/json")) == {"result": {"ok": True}}


def test_counts_evidence_kinds():
    ev = [{"kind": "chunk"}, {"kind": "sql_result"}, {"kind": "chunk"}]
    assert smoke.evidence_kinds(ev) == {"chunk": 2, "sql_result": 1}


def test_token_from_the_environment_first(monkeypatch):
    monkeypatch.setenv("BEARER_TOKEN", "from-env")
    assert smoke.bearer_token() == "from-env"


def test_missing_token_fails_without_a_request(monkeypatch, capsys):
    monkeypatch.setenv("BEARER_TOKEN", "")
    monkeypatch.setattr(smoke, "ROOT", Path("/nonexistent-dir-for-test"))
    assert smoke.main(["--backend", "http://127.0.0.1:9", "--list-only"]) == 1
    assert "BEARER_TOKEN not set" in capsys.readouterr().out
