"""The spending limit: reservations in the control database, and the estimates.

The database tests need ONTOLOGY_BUILD_TEST_DSN and make a database of their own."""
from __future__ import annotations

import ast
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

import httpx
import pytest
import yaml

from backend.app.ingestion import estimates
from backend.app.ingestion.control import cost_figures, cost_text
from backend.app.services import budget, prices, supervised
from backend.tests.baseline.conftest import DSN
from backend.tests.baseline.support import ROOT

needs_database = pytest.mark.skipif(not urlparse(DSN).path.endswith("_test"),
                                    reason="set ONTOLOGY_BUILD_TEST_DSN to a database named *_test")
RUN = "r1"


class StoppedError(Exception):
    """What ends the program in a real run."""


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "models.yaml"
    # One written token costs a dollar, so the amounts below are easy to read.
    path.write_text(yaml.safe_dump({"tasks": {}, "prices": {"m": {"input": 0, "output": 1_000_000}}}), encoding="utf-8")
    monkeypatch.setenv("MODELS_CONFIG_PATH", str(path))
    return path


@pytest.fixture
async def ledger(models: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from backend.app.core.config import _normalize_postgres_dsn, get_settings
    from backend.app.db.local_schema import quoted
    from backend.app.ingestion import databases
    from backend.app.ingestion.control import Control

    dsn = databases.with_name(_normalize_postgres_dsn(DSN), "yegi_budget_test")

    async def drop() -> None:
        async with databases.admin(dsn) as con:
            await con.execute(databases.text(f"DROP DATABASE IF EXISTS {quoted('yegi_budget_test')} WITH (FORCE)"))

    await drop()
    for k, v in {"CONTROL_DATABASE_URL": dsn, "YEGI_BUDGET_RUN": RUN, "YEGI_STAGE": "s", "YEGI_RUN_DIR": tmp_path}.items():
        monkeypatch.setenv(k, str(v))
    get_settings.cache_clear()
    monkeypatch.setattr(budget, "_ledger", budget._Ledger())
    monkeypatch.setattr(supervised, "_State", type("_State", (), {
        "waiting": 0, "parked": 0, "limit": None, "asked": 0, "lowered_at": 0.0, "last_success": 0.0, "stopping": False}))

    def stopped(kind: str, message: str, detail: str = "") -> None:
        supervised._State.stopping = False
        raise StoppedError(kind, message)

    monkeypatch.setattr(supervised, "stop_program", stopped)
    control = await Control.open()
    await control.create(RUN, graph="g", folder=tmp_path, config={}, state={}, stages=[], items=[],
                         plan={"mode": "guided", "max_cost_usd": 10.0})
    yield control
    await control.close()
    get_settings.cache_clear()
    await drop()


async def ask(most: int, costs: float = 1.0, *, error: BaseException | None = None, wait: float = 0,
              model: str = "m") -> str:
    async def send() -> str:
        await asyncio.sleep(wait)
        if error:
            raise error
        return "reply"

    return await budget.charged(budget.Quote("openai", model, "t", tokens_in=5, tokens_out=most), send,
                                lambda r: budget.Used(costs, 5, 1))


async def money(control: Any) -> tuple[float, float]:
    b = await control.budget(RUN)
    return round(b["spent"], 6), round(b["held"], 6)


# --- one request ------------------------------------------------------------

@needs_database
async def test_the_cost_replaces_the_reservation(ledger) -> None:
    assert await ask(4, 1.5) == "reply" and await money(ledger) == (1.5, 0)
    row = (await ledger.all("SELECT * FROM charges"))[0]
    assert (row["state"], row["reserved_usd"], row["usd"], row["stage"]) == ("settled", 4, 1.5, "s")


@needs_database
async def test_tokens_are_kept_with_the_part_served_from_the_cache(ledger) -> None:
    from backend.app.services.llm_router import ChatResult, _used

    async def send() -> str:
        return "reply"

    def as_router(provider: str, prompt: int, cached: int) -> budget.Used:
        return _used(ChatResult(text="x", provider=provider, model="m", prompt_tokens=prompt, completion_tokens=7,
                                cost_usd=0.01, cache_read_tokens=cached))

    await budget.charged(budget.Quote("openai", "m", "t", tokens_in=5, tokens_out=1), send,
                         lambda r: as_router("openai", 100, 60))  # OpenAI counts cached input inside prompt_tokens
    await budget.charged(budget.Quote("anthropic", "m", "t", tokens_in=5, tokens_out=1), send,
                         lambda r: as_router("anthropic", 40, 60))  # Anthropic counts it apart
    rows = await ledger.all("SELECT provider, input_tokens, cached_tokens, output_tokens FROM charges ORDER BY id")
    assert [tuple(r.values()) for r in rows] == [("openai", 100, 60, 7), ("anthropic", 100, 60, 7)]


@needs_database
async def test_a_limit_below_the_first_request_sends_nothing(ledger) -> None:
    with pytest.raises(StoppedError, match="next request can cost up to .11.00"):
        await ask(11)
    assert await money(ledger) == (0, 0) and not await ledger.all("SELECT 1 FROM charges")


@needs_database
async def test_a_raised_limit_continues(ledger) -> None:
    for _ in range(3):
        await ask(4, 3)
    with pytest.raises(StoppedError):
        await ask(4, 3)
    await ledger.set_limits(RUN, 13.0, {})
    await ask(4, 3)
    assert await money(ledger) == (12, 0)


@needs_database
async def test_room_comes_back_when_replies_arrive(ledger) -> None:
    """Two cannot be open at once, yet all four fit: the others wait, they do not stop the run."""
    await asyncio.gather(*(ask(6, 1, wait=0.1) for _ in range(4)))
    assert await money(ledger) == (4, 0)


@needs_database
async def test_a_reply_that_cost_more_is_counted_in_full(ledger) -> None:
    await ask(4, 9.5)
    assert await money(ledger) == (9.5, 0)
    with pytest.raises(StoppedError):
        await ask(1)


@needs_database
async def test_a_reply_without_usage_costs_its_reservation(ledger) -> None:
    await ask(4, None)  # type: ignore[arg-type]
    assert await money(ledger) == (4, 0)


@needs_database
async def test_every_try_is_reserved_and_a_lost_reply_stays_held(ledger) -> None:
    refused = RuntimeError("busy")
    refused.status_code = 503  # type: ignore[attr-defined]
    for error in (refused, httpx.ConnectError("refused"), httpx.ReadTimeout("no reply")):
        with pytest.raises(type(error)):
            await ask(4, error=error)
    assert [r["state"] for r in await ledger.all("SELECT state FROM charges ORDER BY id")] == [
        "released", "released", "uncertain"]
    assert await money(ledger) == (0, 4)
    await ask(4, 3)  # the retry uses what is left
    with pytest.raises(StoppedError, match="4.00 is held for requests whose reply never came"):
        await ask(4, 3)
    assert await ledger.resolve(RUN, charged=False) == (1, 4) and await money(ledger) == (3, 0)


@needs_database
async def test_errors_of_the_client_library(ledger) -> None:
    """What the real client raises: an unreachable server is free, silence is not."""
    from openai import AsyncOpenAI, OpenAIError

    async def silent(_reader: Any, writer: Any) -> None:
        await asyncio.sleep(1)
        writer.close()

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    for url in (f"http://127.0.0.1:{port}/v1", "http://127.0.0.1:9/v1"):
        client = AsyncOpenAI(api_key="k", base_url=url, max_retries=0, timeout=0.3)
        with pytest.raises(OpenAIError):
            await budget.charged(budget.Quote("openai", "m", "t", 1, 1), lambda c=client: c.embeddings.create(
                model="m", input="x"), lambda r: budget.Used(0))
    server.close()
    assert [r["state"] for r in await ledger.all("SELECT state FROM charges ORDER BY id")] == ["uncertain", "released"]


@needs_database
async def test_a_restart_while_reserved(ledger) -> None:
    await ledger.all("INSERT INTO charges (run_id, stage, task, provider, model, reserved_usd, holder) "
                     "VALUES ('r1', 's', 't', 'p', 'm', 4, 'dead')")
    await ledger.all("UPDATE budgets SET held = 4, stages = '{\"s\": 4}'")
    await ledger.close_open_charges(RUN)
    assert (await ledger.budget(RUN))["uncertain"] == 4
    assert await ledger.resolve(RUN, charged=True) == (1, 4) and await money(ledger) == (4, 0)


@needs_database
async def test_a_rented_model_never_leaves_a_request_to_resolve(ledger) -> None:
    """Live test 2026-12-21: two replies of the rented model broke off and were listed
    for `ingest resolve` at "at most $0.0000". The GPU's hours pay for them."""
    with pytest.raises(httpx.ReadTimeout):
        await ask(4, error=httpx.ReadTimeout("no reply"), model="modal/qwen27b")
    with pytest.raises(httpx.ReadTimeout):
        await ask(4, error=httpx.ReadTimeout("no reply"))  # a paid model: may have been billed
    insert = ("INSERT INTO charges (run_id, stage, task, provider, model, reserved_usd, holder) VALUES "
              "(:r, 's', 't', 'p', :m, :u, :h)")
    await ledger.all(insert, r=RUN, m="modal/qwen27b", u=0.0, h="dead")    # a stage program that died
    await ledger.all(insert, r=RUN, m="new-model", u=None, h="dead")       # unknown price
    await ledger.all(insert, r=RUN, m="modal/qwen27b", u=0.0, h="stopped")  # the run stopped
    await budget.abandon("dead")
    await ledger.close_open_charges(RUN)
    rows = await ledger.all("SELECT model, state, usd FROM charges ORDER BY id")
    assert [(r["model"], r["state"]) for r in rows] == [
        ("modal/qwen27b", "released"), ("m", "uncertain"), ("modal/qwen27b", "released"),
        ("new-model", "uncertain"), ("modal/qwen27b", "released")]
    assert all(r["usd"] == 0 for r in rows if r["state"] == "released")
    assert (await ledger.budget(RUN))["uncertain_calls"] == 2


@needs_database
async def test_a_limit_of_one_step(ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    await ledger.set_limits(RUN, None, {"s": 5.0})
    await ask(4, 3)
    with pytest.raises(StoppedError, match="step s has used .3.00 of its limit of .5.00"):
        await ask(4, 3)
    monkeypatch.setenv("YEGI_STAGE", "another")
    await ask(400, 300)


@needs_database
async def test_an_unknown_price_is_refused_under_a_limit(ledger) -> None:
    with pytest.raises(StoppedError, match="price of new-model is not known"):
        await ask(1, model="new-model")
    await ledger.set_limits(RUN, None, {})
    await ask(1, None, model="new-model")  # type: ignore[arg-type]
    assert (await ledger.all("SELECT usd FROM charges"))[0]["usd"] is None  # unknown, not zero
    b = await ledger.budget(RUN)
    assert cost_text(cost_figures(b, None)) == "unknown cost for 1 request (new-model)"
    with pytest.raises(httpx.ReadTimeout):
        await ask(1, model="new-model", error=httpx.ReadTimeout("no reply"))
    assert (await ledger.budget(RUN))["uncertain_calls"] == 1
    assert await ledger.resolve(RUN, charged=True) == (1, None)
    assert (await ledger.budget(RUN))["unknown_calls"] == 2
    await ask(4, 3)
    assert cost_text(cost_figures(await ledger.budget(RUN), None)) == "$3.00 + unknown cost for 2 requests (new-model)"


# One answer of each provider that breaks off after its first words.
_SAID = {
    "openai": [{"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [{"index": 0, "delta": {"content": "The"}, "finish_reason": None}]}],
    "anthropic": [{"type": "message_start", "message": {"id": "x", "type": "message", "role": "assistant", "model": "m",
                                                          "content": [], "stop_reason": None, "stop_sequence": None,
                                                          "usage": {"input_tokens": 9, "output_tokens": 1}}},
                  {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "The"}}]}
_ERROR = {"openai": {"error": {"message": "The server had an error", "type": "server_error"}},
          "anthropic": {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}}


@needs_database
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("how", ["error event", "cut off", "refused"])
async def test_a_reply_that_breaks_off_may_be_billed(ledger, monkeypatch: pytest.MonkeyPatch, provider: str, how: str) -> None:
    """With the real client libraries. Anthropic's raises a status error, with status
    200, for an error inside the stream; only a request refused at the start is free."""
    from backend.app.services.llm_router import AnthropicProvider, OpenAIProvider

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        size = next(int(line.split(b":")[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length"))
        await reader.readexactly(size)
        if how == "refused":
            body = json.dumps(_ERROR[provider]).encode()
            writer.write(b"HTTP/1.1 529 Overloaded\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        else:
            events = _SAID[provider] + ([_ERROR[provider]] if how == "error event" else [])
            body = "".join((f"event: {e['type']}\n" if provider == "anthropic" else "") + f"data: {json.dumps(e)}\n\n"
                           for e in events).encode()
            # A longer answer was promised, so closing here is a broken connection.
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: %d\r\n\r\n" % (
                len(body) + 100) + body)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    monkeypatch.setenv("OPENAI_BASE_URL", url + "/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    client = {"openai": OpenAIProvider, "anthropic": AnthropicProvider}[provider](api_key="k")
    with pytest.raises(Exception) as caught:
        await budget.charged(budget.Quote(provider, "m", "t", 1, 4), lambda: client.chat(
            model="m", system="s", user="u", temperature=0.0, max_tokens=4, timeout=5, response_format=None, stream=True),
            lambda r: budget.Used(r.cost_usd))
    server.close()
    if provider == "anthropic" and how == "error event":
        assert caught.value.status_code == 200
    assert (await ledger.all("SELECT state FROM charges"))[0]["state"] == ("released" if how == "refused" else "uncertain")
    assert await money(ledger) == (0, 0 if how == "refused" else 4)


WORKER = """
import asyncio, random
from backend.app.services import budget, supervised
async def one(seed):
    r = random.Random(seed)
    while True:
        async def send():
            await asyncio.sleep(r.random() / 50)
        await supervised.paid_call({"n": r.random()}, lambda: budget.charged(
            budget.Quote("openai", "m", "t", 0, 2), send, lambda _: budget.Used(r.choice([0.5, 1, 2]))),
            pack=lambda _: {}, unpack=lambda _: None)
async def main(base):
    await asyncio.gather(*(one(base + n) for n in range(10)))
import sys
asyncio.run(main(int(sys.argv[1]) * 100))
"""


@needs_database
async def test_fifty_workers_never_pass_the_limit(ledger, tmp_path: Path) -> None:
    """Five programs with ten requests at a time, all near the end of one limit."""
    await ledger.set_limits(RUN, 60.0, {})
    programs = []
    for n in range(5):
        folder = tmp_path / str(n)
        folder.mkdir()
        programs.append(subprocess.Popen([sys.executable, "-c", WORKER, str(n)], cwd=ROOT, env={
            **os.environ, "YEGI_RUN_DIR": str(folder)}))
    most = 0.0
    while any(p.poll() is None for p in programs):
        b = await ledger.budget(RUN)
        most = max(most, b["spent"] + b["held"])
        await asyncio.sleep(0.02)
    assert [p.returncode for p in programs] == [supervised.EXIT_STOPPED] * 5
    assert {json.loads((tmp_path / str(n) / supervised.PROBLEM).read_text())["kind"] for n in range(5)} == {"budget"}
    spent, held = await money(ledger)
    paid = (await ledger.all("SELECT sum(usd) AS usd FROM charges WHERE state = 'settled'"))[0]["usd"]
    assert most <= 60 + 1e-6 and held == 0 and spent == pytest.approx(paid)
    assert 58 < spent <= 60  # the limit is also used: less than one reservation is left


@needs_database
async def test_spending_from_before_is_kept(ledger) -> None:
    from backend.app.db.local_schema import CONTROL, CONTROL_SCHEMA, apply_steps

    await ledger.all("DROP SCHEMA control CASCADE")
    await apply_steps(ledger.engine, CONTROL_SCHEMA, CONTROL[:1])
    await ledger.all("INSERT INTO runs (id, status, mode, graph_database, plan, config, folder) VALUES "
                     "('old', 'completed', 'guided', 'g', '{\"max_cost_usd\": 5}', '{}', 'f'), "
                     "('empty', 'cancelled', 'guided', 'g', '{\"max_cost_usd\": null}', '{}', 'f')")
    await ledger.all("INSERT INTO spending VALUES ('old', 'a', 'p', 'm', 3, 10, 20, 1.5), ('old', 'a', 'p', 'n', 1, 1, 2, 0.5), ('empty', 'a', 'p', 'new', 2, 5, 5, 0), "
                     "('empty', 'a', 'p', 'modal/qwen27b', 1, 5, 5, 0)")
    assert await apply_steps(ledger.engine, CONTROL_SCHEMA, CONTROL) == len(CONTROL) - 1
    b = await ledger.budget("old")
    assert (b["cap"], b["spent"], b["held"], b["stages"]) == (5, 2, 0, {"a": 2})
    assert (await ledger.budget("empty"))["cap"] is None
    assert (await ledger.all("SELECT sum(calls) AS n FROM charges"))[0]["n"] == 7
    b = await ledger.budget("empty")
    assert (b["unknown_models"], b["unknown_calls"], b["known_calls"]) == (["new"], 2, 1)  # 0 had meant either
    assert cost_text(cost_figures(b, None)) == "$0.00 + unknown cost for 2 requests (new) + GPU time, which is not counted yet"


# --- outside a run ----------------------------------------------------------

async def test_outside_a_run_nothing_is_reserved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("YEGI_BUDGET_RUN", raising=False)
    monkeypatch.setattr(budget, "_ledger", None)
    assert await ask(1) == "reply"


def test_no_other_code_creates_a_client_of_a_paid_provider() -> None:
    """Each request must pass budget.charged, and the library must not repeat one by itself."""
    # concurrency_sizing.py: the plan's rate-limit probes (a few tokens per model). There is no
    # run yet to reserve against; control.create records them in the run's ledger (step `plan`).
    allowed = {"llm_router.py", "embeddings.py", "table_extract.py", "concurrency_sizing.py"}
    found = set()
    for path in (ROOT / "backend" / "app").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if name in {f"{a}{p}" for a in ("", "Async") for p in ("OpenAI", "AzureOpenAI", "Anthropic", "Groq")}:
                found.add(path.name)
                retries = [k.value for k in node.keywords if k.arg == "max_retries"]
                assert retries and ast.literal_eval(retries[0]) == 0, f"{path}:{node.lineno}"
    assert found == allowed


# --- prices -----------------------------------------------------------------

def test_every_shipped_model_has_a_price(monkeypatch: pytest.MonkeyPatch) -> None:
    for preset in (ROOT / "config").glob("models*.example.yaml"):
        monkeypatch.setenv("MODELS_CONFIG_PATH", str(preset))
        tasks = yaml.safe_load(preset.read_text(encoding="utf-8"))["tasks"]
        assert set(prices.without_price(tasks)) <= {"__DEEPINFRA_FLASH_MODEL__"}, preset.name


def test_prices(models: Path) -> None:
    assert prices.price_of("m").usd(0, 1) == 1 and prices.price_of("nobody") is None
    sol = prices.price_of("gpt-6.2-sol")
    assert sol.usd(1e6, 1e6, cached=1e6) == pytest.approx(2 + 10 + 0.10)
    haiku = prices.price_of("claude-haiku-5-5")
    assert haiku.usd(100_001, 0) == pytest.approx(5 * haiku.usd(100_000, 0), rel=1e-4)
    for rented in ("modal/qwen27b", "someone/qwen27b-h200-10171830", "someone/flash-b200-10171830"):
        assert prices.is_rented(rented) and prices.price_of(rented).usd(1e6, 1e6) == 0
    assert not prices.is_rented("Qwen/Qwen3.8-27B")


# --- estimates --------------------------------------------------------------

def _estimate(tokens: int, documents: int, preset: str = "models.example.yaml", past: Any = None, **plan: Any) -> dict[str, Any]:
    each = tokens // documents
    items = [{"path": str(n), "status": "eligible", "kind": "txt", "tokens_low": each, "tokens_high": each}
             for n in range(documents)]
    return estimates.estimate({"test_run": False, "test_documents": 5, "data_tables": 0, "ontology_mode": "expand-only",
                               "corpus": "full", "pdf_tables": False, "classes_from_tables": False, "testset": None, **plan},
                              items, yaml.safe_load((ROOT / "config" / preset).read_text(encoding="utf-8")), past)


# These builds ran on OpenAI models (the default preset then had only Stage 1 on
# Groq); since 2026-12-26 the default runs 16 tasks on Groq, so they are compared
# with the OpenAI preset.
OPENAI = "models.openai.example.yaml"


@pytest.mark.parametrize(("cost", "tokens", "documents", "plan"), [
    (36.5, 842_000, 23, {"preset": OPENAI}), (1.97, 36_000, 3, {"preset": OPENAI}),
    (2.16, 24_883, 6, {"data_tables": 2, "test_run": True, "preset": OPENAI}),
    (11.43, 70_167, 4, {"data_tables": 5, "preset": "models.anthropic.example.yaml"})])
def test_estimates_agree_with_builds_that_were_paid_for(models: Path, cost: float, tokens: int, documents: int,
                                                        plan: dict[str, Any]) -> None:
    e = _estimate(tokens, documents, **plan)
    assert e["low"] < cost < e["high"] and e["expected"] == pytest.approx(cost, rel=0.25)


def test_estimate_says_what_it_leaves_out(models: Path) -> None:
    spec = yaml.safe_load((ROOT / "config" / "models.example.yaml").read_text(encoding="utf-8"))
    spec["tasks"]["entity_extract"]["model"] = "new-model"
    spec["tasks"]["concept_extract"]["model"] = "modal/qwen27b"
    items = [{"path": "a", "status": "eligible", "kind": "pdf", "tokens_low": 9000, "tokens_high": 11000}]
    e = estimates.estimate({"test_run": False, "test_documents": 5, "data_tables": 0, "ontology_mode": "keep", "corpus": "full",
                            "pdf_tables": True, "classes_from_tables": False, "testset": None}, items, spec)
    said = "\n".join(estimates.lines(e, 0.01))
    assert e["unknown"] == ["new-model"] and "price is not known: new-model" in said and "+ unknown cost" in said
    assert "Not included: the rented GPU" in said and "below the expected cost" in said
    assert "expand-ontology" not in e["stages"] and e["stages"]["register-documents"]["low"] < 0.001


def test_finished_runs_correct_the_estimate(models: Path) -> None:
    rows = [{"stage": "extract-entities", "usd": u, "expected": 1.0} for u in (1.4, 1.5, 9.0)] + [
        {"stage": "enrich-geo", "usd": 5.0, "expected": 0.001}, {"stage": "generate-artifacts", "usd": 50.0, "expected": 1.0}]
    past = estimates.corrections(rows)
    # three runs count fully, a single one for a third
    assert past == {"extract-entities": 1.5, "generate-artifacts": pytest.approx(2.0 ** (1 / 3))}
    plain, corrected = _estimate(10**6, 5), _estimate(10**6, 5, past=past)
    assert corrected["stages"]["extract-entities"]["expected"] == pytest.approx(
        1.5 * plain["stages"]["extract-entities"]["expected"], rel=1e-3)
    assert corrected["stages"]["expand-ontology"] == plain["stages"]["expand-ontology"]


def test_the_finance_smoke_build_agrees_with_its_estimate(models: Path) -> None:
    """$4.20 for 120,958 document tokens over 2,425 source classes (2026-12-29);
    the estimate before it said $2.50, whatever the size of the ontology."""
    big = _estimate(120_958, 4, preset=OPENAI, source_classes=2_425)["stages"]["expand-ontology"]
    small = _estimate(120_958, 4, preset=OPENAI)["stages"]["expand-ontology"]
    assert big["expected"] == pytest.approx(4.20, rel=0.15) and big["low"] < 4.20 < big["high"]
    assert small["expected"] < big["expected"]


async def test_a_worker_that_stopped_stops_its_parent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PDF tables are read by programs of their own, one for each file."""
    from backend.app.services import table_extract

    said = []
    monkeypatch.setenv("YEGI_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("YEGI_BUDGET_RUN", raising=False)
    monkeypatch.setenv("GRAPHRAG_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(supervised, "_State", type("_State", (), {"waiting": 0, "parked": 0, "stopping": False, "limit": None, "asked": 0, "lowered_at": 0.0}))
    (tmp_path / supervised.PROBLEM).write_text('{"kind": "budget", "message": "no money"}', encoding="utf-8")
    (tmp_path / "a.pdf").write_bytes(b"x")

    def stopped(kind: str, message: str, detail: str = "") -> None:
        said.append((kind, message))
        raise StoppedError

    monkeypatch.setattr(supervised, "stop_program", stopped)
    spawn = asyncio.create_subprocess_exec

    async def ends_with_75(*_cmd: Any, **kw: Any) -> Any:
        return await spawn(sys.executable, "-c", "raise SystemExit(75)", **kw)

    monkeypatch.setattr(table_extract, "asyncio", SimpleNamespace(**{
        **vars(asyncio), "create_subprocess_exec": ends_with_75}))
    with pytest.raises(StoppedError):
        await table_extract._drive_subprocess_workers([tmp_path / "a.pdf"], run_cache_dir=None, use_vision=True, concurrency=1)
    assert said == [("budget", "no money")]


@needs_database
async def test_the_models_of_a_run_come_from_its_ledger(ledger, monkeypatch) -> None:
    """Every model asked, with its tasks: also an unconfirmed request, not a refused one, not another run's."""
    from backend.app.prebuilt.build import models_and_uses

    rows = [(RUN, "class_proposal", "big", "settled"), (RUN, "class_proposal", "big", "settled"),
            (RUN, "rate-limit probe", "big", "settled"), (RUN, "summary_question_gen", "small", "uncertain"),
            (RUN, "summary_revise", "small", "settled"), (RUN, "rate-limit probe", "another", "settled"),
            (RUN, "class_proposal", "refused", "released")]
    for run, task, model, state in rows:
        await ledger.all("INSERT INTO charges (run_id, stage, task, provider, model, state, reserved_usd, "
                         "holder) VALUES (:r, 's', :t, 'p', :m, :s, 0, 'h')", r=run, t=task, m=model, s=state)
    asked = await budget.models_used()
    assert asked == {"another": ["rate-limit probe"], "big": ["class_proposal", "rate-limit probe"],
                     "small": ["summary_question_gen", "summary_revise"]}
    assert models_and_uses(asked) == [
        "big (proposing classes, reading the rate limit before the build)",
        "small (writing and checking summaries of the documents)",
        "another (only reading the rate limit before the build)"]
    monkeypatch.setenv("YEGI_BUDGET_RUN", "another-run")
    assert await budget.models_used() == {}
    monkeypatch.delenv("YEGI_BUDGET_RUN")
    assert await budget.models_used() == {}
