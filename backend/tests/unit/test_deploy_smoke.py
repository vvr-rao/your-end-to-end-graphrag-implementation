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
    assert "BEARER_TOKEN is not set" in capsys.readouterr().out


def _questions_asked(monkeypatch, argv):
    """Which questions main() asks, with the network calls stubbed."""
    asked = []
    monkeypatch.setenv("BEARER_TOKEN", "a-test-token-long-enough-for-the-check-0123")

    class Client:
        def __init__(self, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, path):
            return httpx.Response(200, json={"status": "ok"})

    monkeypatch.setattr(smoke.httpx, "Client", Client)
    monkeypatch.setattr(smoke, "mcp_session", lambda client, c: {"x": "y"})
    monkeypatch.setattr(smoke, "mcp_tools", lambda client, c, h: None)
    monkeypatch.setattr(smoke, "rest_question", lambda client, c, name, q, mode, tables: asked.append(("rest", tables)))
    monkeypatch.setattr(smoke, "mcp_question", lambda client, c, h, q, mode, tables: asked.append(("mcp", tables)))
    code = smoke.main(["--backend", "http://x", *argv])
    return code, asked


def test_the_table_question_is_optional(monkeypatch, capsys):
    code, asked = _questions_asked(monkeypatch, ["--doc-question", "d"])
    assert code == 0 and asked == [("rest", False), ("mcp", False)]
    assert "SKIP  table questions" in capsys.readouterr().out
    code, asked = _questions_asked(monkeypatch, ["--doc-question", "d", "--table-question", "t"])
    assert asked == [("rest", False), ("rest", True), ("mcp", False), ("mcp", True)]


def test_help_explains_both_questions(capsys):
    import pytest

    with pytest.raises(SystemExit):
        smoke.main(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "DOCUMENTS answer" in out and "optional: a question the graph's DATA TABLES answer" in out
