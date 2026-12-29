#!/usr/bin/env python3
"""Check a deployed backend end to end: health, a document question and
(when given) a data-table question over REST, then the same over MCP.

In the ingestion container (no Python needed on this computer):

    docker compose run --rm --no-deps --entrypoint python ingestion scripts/deploy_smoke.py \
        --backend https://<backend>.onrender.com --doc-question "..." [--table-question "..."]
    docker compose run --rm --no-deps --entrypoint python ingestion scripts/deploy_smoke.py \
        --backend https://<backend>.onrender.com --list-only   # no model calls

The bearer token is read from BEARER_TOKEN in the environment or .env and is
never printed. Each check prints PASS / FAIL; the exit code is non-zero when
any check fails. Questions cost what a normal question costs (cents).
Works the same on Linux, macOS and Windows (no shell, UTF-8 I/O).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _skillutil import ROOT  # noqa: E402

MCP_ACCEPT = "application/json, text/event-stream"


def bearer_token() -> str:
    """BEARER_TOKEN from the environment, else from .env. Never printed."""
    tok = os.environ.get("BEARER_TOKEN", "").strip()
    if tok:
        return tok
    env = Path(os.environ.get("YEGI_ENV_FILE", ROOT / ".env"))
    if env.is_file():
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k.strip() == "BEARER_TOKEN":
                return v.strip().strip('"').strip("'")
    return ""


def sse_or_json(resp: httpx.Response) -> dict:
    """An MCP reply is either plain JSON or a server-sent-event stream whose
    `data:` lines carry the JSON-RPC message."""
    ctype = resp.headers.get("content-type", "")
    if "text/event-stream" in ctype:
        msg: dict = {}
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    msg = json.loads(payload)
        return msg
    return resp.json() if resp.content else {}


class Checks:
    def __init__(self) -> None:
        self.failed = 0

    def report(self, name: str, ok: bool, detail: str = "") -> bool:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  -- {detail}" if detail else ""), flush=True)
        self.failed += 0 if ok else 1
        return ok


def evidence_kinds(evidence: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for ev in evidence or []:
        out[ev.get("kind", "?")] = out.get(ev.get("kind", "?"), 0) + 1
    return out


def rest_question(client: httpx.Client, c: Checks, name: str, question: str,
                  mode: str, tables: bool) -> None:
    r = client.post("/qa", json={"question": question, "mode": mode,
                                 "use_structured_data": tables})
    if not c.report(f"{name}: HTTP 200", r.status_code == 200, f"status {r.status_code}"):
        print("      " + r.text[:300])
        return
    body = r.json()
    kinds = evidence_kinds(body.get("evidence"))
    c.report(f"{name}: answer returned", bool((body.get("answer") or "").strip()),
             f"{body.get('wall_seconds', 0):.1f}s, ${body.get('cost_usd', 0):.4f}")
    if tables:
        c.report(f"{name}: table rows in evidence", kinds.get("sql_result", 0) > 0, f"evidence {kinds}")
    else:
        c.report(f"{name}: document passages in evidence", kinds.get("chunk", 0) > 0, f"evidence {kinds}")
    print("      answer: " + " ".join((body.get("answer") or "").split()))


def mcp_session(client: httpx.Client, c: Checks) -> dict[str, str] | None:
    headers = {"Accept": MCP_ACCEPT}
    r = client.post("/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                   "clientInfo": {"name": "deploy-smoke", "version": "1"}}})
    ok = r.status_code == 200 and "result" in sse_or_json(r)
    if not c.report("MCP: initialize", ok, f"status {r.status_code}"):
        print("      " + r.text[:300])
        return None
    sid = r.headers.get("mcp-session-id")
    if sid:
        headers["mcp-session-id"] = sid
    client.post("/mcp", headers=headers,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    return headers


def mcp_tools(client: httpx.Client, c: Checks, headers: dict[str, str]) -> None:
    r = client.post("/mcp", headers=headers,
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tools = {t["name"]: t for t in (sse_or_json(r).get("result") or {}).get("tools", [])}
    c.report("MCP: tools listed", bool(tools), f"{len(tools)} tools")
    for name in ("qa_ask", "conversation_turn"):
        props = ((tools.get(name) or {}).get("inputSchema") or {}).get("properties") or {}
        c.report(f"MCP: {name} takes use_structured_data", "use_structured_data" in props)


def mcp_question(client: httpx.Client, c: Checks, headers: dict[str, str],
                 question: str, mode: str, tables: bool = True) -> None:
    name = f"MCP: qa_ask ({'tables' if tables else 'documents'})"
    r = client.post("/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "qa_ask", "arguments": {
            "question": question, "mode": mode, "use_structured_data": tables}}})
    msg = sse_or_json(r)
    result = msg.get("result") or {}
    text = "".join(part.get("text", "") for part in result.get("content", []) if isinstance(part, dict))
    if not c.report(f"{name} answered",
                    r.status_code == 200 and bool(text) and not result.get("isError"),
                    f"status {r.status_code}"):
        print("      " + (text or json.dumps(msg))[:300])
        return
    try:
        body = json.loads(text)
    except ValueError:
        body = {}
    kinds = evidence_kinds(body.get("evidence"))
    if tables:
        c.report(f"{name}: table rows in evidence", kinds.get("sql_result", 0) > 0, f"evidence {kinds}")
    else:
        c.report(f"{name}: document passages in evidence", kinds.get("chunk", 0) > 0, f"evidence {kinds}")
    print(f"      {body.get('wall_seconds', 0):.1f}s, ${body.get('cost_usd', 0):.4f}")
    print("      answer: " + " ".join((body.get("answer") or "").split()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", required=True, help="backend base URL, e.g. https://x.onrender.com")
    ap.add_argument("--doc-question",
                    help="a question the deployed graph's DOCUMENTS answer; asked over REST and MCP, it passes when "
                         "the answer cites document evidence. Needed unless --list-only")
    ap.add_argument("--table-question",
                    help="optional: a question the graph's DATA TABLES answer; asked with data tables on, it passes "
                         "when table rows are in the evidence. Leave it out when the graph has no data tables")
    ap.add_argument("--mode", default="simple_qa", choices=("simple_qa", "deep_research"))
    ap.add_argument("--list-only", action="store_true",
                    help="health + MCP tool list only (no model calls)")
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="seconds per request (a sleeping free-tier backend takes ~60 s to wake)")
    args = ap.parse_args(argv)
    if not args.list_only and not args.doc_question:
        ap.error("--doc-question is required unless --list-only (--table-question is optional)")

    token = bearer_token()
    sys.path.insert(0, str(ROOT))
    from backend.app.core.token_check import MAKE_ONE, token_problem

    if problem := token_problem(token):
        print(f"FAIL  {problem} {MAKE_ONE} (On Render, run render-init again after that.)")
        return 1
    c = Checks()
    with httpx.Client(base_url=args.backend.rstrip("/"), timeout=args.timeout,
                      headers={"Authorization": f"Bearer {token}"}) as client:
        r = client.get("/health")
        c.report("health", r.status_code == 200, f"status {r.status_code}")
        if r.status_code == 200 and (database := r.json().get("database")):  # not in older versions
            c.report("database revision", database == "ok",
                     database if database != "behind" else "behind: back it up, then run db-migrate against it")
        headers = mcp_session(client, c)
        if headers:
            mcp_tools(client, c, headers)
        if not args.list_only:
            rest_question(client, c, "REST document question", args.doc_question, args.mode, False)
            if args.table_question:
                rest_question(client, c, "REST table question", args.table_question, args.mode, True)
            else:
                print("SKIP  table questions (no --table-question: the graph may have no data tables)")
            if headers:
                mcp_question(client, c, headers, args.doc_question, args.mode, tables=False)
                if args.table_question:
                    mcp_question(client, c, headers, args.table_question, args.mode, tables=True)
    print(f"\n{'ALL PASSED' if not c.failed else f'{c.failed} CHECK(S) FAILED'}")
    return 1 if c.failed else 0


if __name__ == "__main__":
    sys.exit(main())
