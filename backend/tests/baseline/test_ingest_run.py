"""Whole runs of `cli ingest` with invented model replies: one that is left alone,
and others that are killed or stopped in every way and must end the same.

Needs ONTOLOGY_BUILD_TEST_DSN. The runs use databases of their own, made and
dropped here. CI runs these on Linux."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

import pytest
import yaml

from backend.tests.baseline.conftest import DSN
from backend.tests.baseline.fake_openai import FakeOpenAI, models_for_fake
from backend.tests.baseline.support import DATA, ROOT, graph_summary

pytestmark = pytest.mark.skipif(not urlparse(DSN).path.endswith("_test"),
                                reason="set ONTOLOGY_BUILD_TEST_DSN to a database named *_test")
GRAPH = "yegi_ingest_test"
LEASE = 4


def _dsn(name: str) -> str:
    from backend.app.core.config import _normalize_postgres_dsn
    from backend.app.ingestion.databases import with_name

    return with_name(_normalize_postgres_dsn(DSN), name)


async def _drop_all() -> list[str]:
    from sqlalchemy import text

    from backend.app.db.local_schema import quoted
    from backend.app.ingestion.databases import admin

    async with admin(_dsn(GRAPH)) as con:
        found = (await con.execute(text("SELECT datname FROM pg_database WHERE datname LIKE :p"), {
            "p": GRAPH.replace("_", r"\_") + "%"})).scalars().all()
        for name in found:
            await con.execute(text(f"DROP DATABASE {quoted(name)} WITH (FORCE)"))
        return list(found)


class World:
    """One installation: folders, databases and the fake provider."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from backend.app.db.engine import dispose_engine
        from backend.app.db.local_schema import create_database
        from backend.app.services.conversation_store import setup_conversations

        self.tmp, self.patch = tmp, monkeypatch
        self.documents = tmp / "documents"
        shutil.copytree(DATA / "texts", self.documents)
        self.fake = FakeOpenAI("replies.json", "replies_ingest.json")
        models_for_fake(tmp / "models.yaml")
        self.configure()
        for key, value in {
            "OPENAI_BASE_URL": self.fake.url, "DATABASE_URL": _dsn(GRAPH), "CONVERSATIONS_DATABASE_URL": _dsn(GRAPH + "_chat"),
            "APP_CONFIG_PATH": tmp / "config.yaml", "MODELS_CONFIG_PATH": tmp / "models.yaml",
            # A key without langsmith.user: every upload is tried, and refused before anything is sent.
            "LANGSMITH_API_KEY": "not-a-key", "GRAPHRAG_CACHE_ROOT": tmp / "cache", "YEGI_OUTAGE_WAIT_SECONDS": "0.2", "YEGI_OUTAGE_CHECKS": "2",
        }.items():
            monkeypatch.setenv(key, str(value))
        self.fresh()

        async def prepare() -> None:
            await _drop_all()
            await create_database(_dsn(GRAPH))
            await setup_conversations()
            await dispose_engine()

        asyncio.run(prepare())
        self.processes: list[tuple[str, Any]] = []
        popen = subprocess.Popen

        def started(command: list[str], **kw: Any) -> Any:
            p = popen(command, **kw)
            if "YEGI_STAGE" in (kw.get("env") or {}):
                self.processes.append((kw["env"]["YEGI_STAGE"], p))
                self.on_start(kw["env"]["YEGI_STAGE"], p)
            return p

        self.on_start = lambda stage, process: None
        monkeypatch.setattr("backend.app.ingestion.stages.CORE", [])  # 700 classes that only take time
        monkeypatch.setattr("backend.app.ingestion.engine.subprocess.Popen", started)

    def configure(self, **ingestion: Any) -> None:
        config = yaml.safe_load((ROOT / "config" / "config.example.yaml").read_text(encoding="utf-8"))
        config["ingestion"] |= {"runs_dir": str(self.tmp / "runs"), "lease_seconds": LEASE, "test_documents": 2,
                                "source_wait_seconds": 0.1, "min_free_disk_mb": 1} | ingestion
        # One request at a time, so nothing else is lost in a kill. A run takes no
        # concurrency number from config.yaml (M7e): the machine it measures allows one.
        from backend.app.ingestion import concurrency

        self.patch.setattr(concurrency, "machine_now", lambda *a, **k: concurrency.Machine(
            memory_mb=concurrency.CALL_MB, cpus=1 / concurrency.CALLS_PER_CPU, connections=1,
            connections_why="this test: one at a time"))
        (self.tmp / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    def fresh(self) -> None:
        from backend.app.core.config import get_settings
        from backend.app.db.engine import reset_engine_cache

        get_settings.cache_clear()
        reset_engine_cache()

    def close(self) -> None:
        self.fake.close()
        self.fresh()
        asyncio.run(_drop_all())

    # --- using it ---

    def ingest(self, *args: Any) -> int:
        from backend.app.ingestion.cli import add_parser

        parser = argparse.ArgumentParser()
        add_parser(parser.add_subparsers())
        parsed = parser.parse_args(["ingest", *map(str, args)])
        self.fresh()
        return parsed.func(parsed)

    def start(self, *args: Any, ontology: bool = True) -> int:
        source = ["--ontology", DATA / "trials_ontology.zip"] if ontology else []
        if "--choose-for-me" not in args and "--where" not in args:
            args = (*args, "--where", "local")  # GUIDED step 11
        return self.ingest("start", *(["--documents", self.documents] if self.documents else []), *source, "--output-dir", self.tmp / "out", *args)

    def alone(self, *args: Any) -> int:
        return self.approving(self.start("--choose-for-me", "--max-cost-usd", 1, "--accept-ontologies", *args))

    def approving(self, code: int) -> int:
        """A person approves each review the run stops at: with CHOOSE FOR ME too,
        only the ontology reviews pass alone (--accept-ontologies)."""
        while code == 3 and (r := self.run())["status"] == "awaiting user" and (r["problem"] or {}).get("kind") == "review":
            code = self.ingest("approve", r["id"])
        return code

    def control(self, sql: str, **args: Any) -> list[dict[str, Any]]:
        from backend.app.ingestion.control import Control

        async def go() -> list[dict[str, Any]]:
            c = await Control.open()
            try:
                return await c.all(sql, **args)
            finally:
                await c.close()

        self.fresh()
        return asyncio.run(go())

    def run(self) -> dict[str, Any]:
        return self.control("SELECT * FROM runs ORDER BY created_at DESC LIMIT 1")[0]

    def graph(self, name: str = GRAPH) -> dict[str, Any]:
        from backend.app.ingestion.databases import connect

        async def go() -> dict[str, Any]:
            async with connect(_dsn(name)) as con:
                return await graph_summary(con)

        return asyncio.run(go())

    def uploads(self) -> list[str]:
        """The steps that tried to send statistics to LangSmith."""
        return [p.name for p in sorted(Path(self.run()["folder"]).glob("logs/*.log"))
                if "[langsmith]" in p.read_text(encoding="utf-8")]

    def databases(self) -> list[str]:
        from sqlalchemy import text

        from backend.app.ingestion.databases import admin

        async def go() -> list[str]:
            async with admin(_dsn(GRAPH)) as con:
                return sorted((await con.execute(text("SELECT datname FROM pg_database"))).scalars())

        return [n.removeprefix(GRAPH) for n in asyncio.run(go()) if n.startswith(GRAPH)]

    def chat_status(self) -> str:
        from backend.app.services.chat_pause import GraphUpdating, answering

        async def go() -> str:
            from backend.app.db.engine import dispose_engine

            try:
                async with answering():
                    return "answers"
            except GraphUpdating:
                return "updating"
            finally:
                await dispose_engine()

        self.fresh()
        return asyncio.run(go())


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    w = World(tmp_path, monkeypatch)
    yield w
    w.close()


@pytest.fixture(scope="module")
def undisturbed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SimpleNamespace]:
    """The result every other run is compared with."""
    with pytest.MonkeyPatch.context() as mp:
        w = World(tmp_path_factory.mktemp("undisturbed"), mp)
        try:
            assert w.alone() == 0, w.run()["problem"]
            assert not w.fake.unexpected, w.fake.unexpected[0]
            yield SimpleNamespace(graph=w.graph(), requests=Counter(w.fake.requests), databases=w.databases(),
                                  run=w.run(), uploads=w.uploads(), probes=list(w.fake.probes), tmp=w.tmp,
                                  probe_charges=w.control("SELECT * FROM charges WHERE stage = 'plan'"),
                                  events=w.control("SELECT * FROM events ORDER BY id"), stages=w.control("SELECT * FROM stages ORDER BY position"))
        finally:
            w.close()


def _paid(requests: Counter[tuple[str, str]]) -> Counter[tuple[str, str]]:
    """Without the embeddings: the same text may be asked for twice at the same
    moment, before the first vector is saved."""
    return Counter({k: n for k, n in requests.items() if k[0] != "embeddings"})


def test_a_whole_run(undisturbed: SimpleNamespace) -> None:
    """Also the test run on two of the three documents: the full run asks for
    nothing the test run already has."""
    assert undisturbed.run["status"] == "completed"
    stages = [s["name"] for s in undisturbed.stages]
    assert "test: extract-entities" in stages and stages[-1] == "publish"
    assert undisturbed.graph["documents"] == 3 and undisturbed.graph["entities"] == 4
    assert max(_paid(undisturbed.requests).values()) == 1
    assert undisturbed.databases == ["", f"_before_{undisturbed.run['id']}", "_chat", "_control"]
    assert not (Path(undisturbed.run["folder"]) / "replies.jsonl").exists()


def test_the_run_is_sized_from_the_providers_limits(undisturbed: SimpleNamespace) -> None:
    """One probe per model, in the ledger; the run's own config.yaml has the values the
    plan shows, from the fake's 10M TPM / 10k RPM headers, not a number from a file."""
    import yaml

    probes = undisturbed.probes
    assert probes and len(probes) == len(set(probes))
    assert sorted(c["model"] for c in undisturbed.probe_charges) == sorted(probes)
    assert all(c["state"] == "settled" and c["task"] == "rate-limit probe" for c in undisturbed.probe_charges)
    planned = undisturbed.run["plan"]["concurrency"]["values"]
    used = yaml.safe_load((Path(undisturbed.run["folder"]) / "config.yaml").read_text(encoding="utf-8"))
    assert {k: v["value"] for k, v in planned.items()} == {k: used["concurrency"][k] for k in planned}
    assert not any(v["limited_by"].startswith("the rate limits are unknown") for v in planned.values())
    # Each step's gate starts where the plan said and may rise to the ceiling written above.
    folder = Path(undisturbed.run["folder"])
    starts = json.loads((folder / "requests-start.json").read_text(encoding="utf-8"))
    assert starts["extract-entities"] and all(r["start"] <= r["ceiling"] for r in starts["extract-entities"].values())
    # What the steps measured is kept per step, and saved for the next plan.
    kept = json.loads((folder / "requests-extract-entities.json").read_text(encoding="utf-8"))
    assert any(m["measured"] for m in kept["models"].values())
    shapes = json.loads((undisturbed.tmp / "cache" / "request-shapes.json").read_text(encoding="utf-8"))
    assert any(k.endswith("/entity_extract") and v["n"] > 0 and v["seconds"] > 0 for k, v in shapes.items())


def test_a_test_covering_most_documents_is_not_paid_for_again(undisturbed: SimpleNamespace, world: World) -> None:
    """The test (2 of 3 documents) runs in the working copy as the first part of
    the run: the full run only adds the third. In a separate copy (the setting
    turned off) the full run reads all three again. The graph is the same."""
    copied = next(s for s in undisturbed.stages if s["name"] == "copy-for-test")
    assert "in the working copy" in copied["result"]["message"]
    assert undisturbed.run["plan"]["test_in_working_copy"] is True

    def passages(stages: list[dict[str, Any]], name: str) -> int:
        return int(next(s for s in stages if s["name"] == name)["result"]["message"].split(" passages read")[0]
                   .replace(",", ""))

    world.configure(test_in_working_copy_from=1.1)
    assert world.alone() == 0, world.run()["problem"]
    separate = world.control("SELECT * FROM stages WHERE run_id = :r ORDER BY position", r=world.run()["id"])
    assert "in a separate copy" in next(s for s in separate if s["name"] == "copy-for-test")["result"]["message"]
    assert world.run()["plan"]["test_in_working_copy"] is False
    assert world.graph() == undisturbed.graph
    for step in ("extract-entities", "generate-artifacts"):  # the full run reads only the third document
        assert passages(undisturbed.stages, step) < passages(separate, step), step
    # Here the repeated requests are answered from the run's reply journal, as the
    # fake replies never vary. In a real run they differ (other batches, other
    # replies before them) and are paid again: not reading them is what saves.
    # The estimate counts the full run's documents the same way: only the rest.
    def extraction(run: dict[str, Any]) -> float:
        return run["plan"]["estimate"]["stages"]["extract-entities"]["expected"]
    assert extraction(undisturbed.run) < extraction(world.run())


def test_the_statistics_of_a_run(undisturbed: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    from backend.app.ingestion.cli import _show_statistics

    run = undisturbed.run
    saved = json.loads((Path(run["folder"]) / "statistics.json").read_text(encoding="utf-8"))
    assert saved == run["state"]["statistics"]
    assert saved["cost"]["spent_usd"] > 0 and saved["cost"]["unknown_cost_requests"] == 0
    assert saved["entities"] + saved["concepts"] == undisturbed.graph["entities"]
    stats = json.loads((Path(run["state"]["ontology"]) / "stats.json").read_text(encoding="utf-8"))
    assert saved["classes_created"] == len(stats["created_classes"]) > 0
    # Once, at the end with the cost: not by the test run, and not by each step.
    assert undisturbed.uploads == []
    said = [e["message"] for e in undisturbed.events if e["kind"] == "langsmith"]
    assert said == ["Statistics and cost saved locally (LangSmith is not set up)."]
    _show_statistics(run["state"])
    shown = capsys.readouterr().out
    for part in ("Classes:", "Entities:", "Concepts:", "Relationships:", "Cost: $", "Summary chunks:", "without concepts:"):
        assert part in shown


def test_killing_every_stage_changes_nothing(world: World, undisturbed: SimpleNamespace) -> None:
    """Each program is killed once: during its second paid request, or shortly
    after its start when it pays nothing."""
    killed: set[str] = set()
    interrupted: list[tuple[str, str]] = []
    in_stage: Counter[str] = Counter()

    def before(task: str) -> None:
        stage, process = world.processes[-1]
        in_stage[stage] += 1
        if stage not in killed and in_stage[stage] == 2:  # one reply is saved by now
            killed.add(stage)
            interrupted.extend(world.fake.interrupt(lambda: (process.kill(), process.wait())))

    def on_start(stage: str, process: Any) -> None:
        if stage in FREE and stage not in killed:
            killed.add(stage)
            threading.Timer(2.0, process.kill).start()

    FREE = {"merge", "load-ontology", "enrich-time", "graph-stats", "eval-corpus"}
    world.fake.before, world.on_start = before, on_start
    assert world.alone() == 0, world.run()["problem"]
    assert not world.fake.unexpected, world.fake.unexpected[0]
    assert killed >= FREE | {"expand-ontology", "test: register-documents", "test: extract-entities",
                             "test: generate-artifacts", "register-documents", "extract-entities"}, killed
    assert world.graph() == undisturbed.graph
    # Only a request that was cut off is sent twice; every saved reply is used again.
    again = Counter(world.fake.requests) - Counter(interrupted)
    assert _paid(again) == _paid(undisturbed.requests)
    assert set(again) == set(undisturbed.requests) and not again - undisturbed.requests


# --- one step at a time -----------------------------------------------------

class Short(World):
    """A run that has only the given steps, on an ontology made before, in a
    database that is migrated. Steps take seconds instead of minutes."""

    def begin(self, steps: list[str], *args: Any, guided: bool = False, approve: bool = True,
              accept: bool = True) -> int:
        from sqlalchemy import text

        from backend.app.ingestion.databases import admin

        async def migrated() -> None:
            async with admin(_dsn(GRAPH)) as con:
                template = urlparse(DSN).path[1:]
                await con.execute(text(f'DROP DATABASE "{GRAPH}"'))
                await con.execute(text(f'CREATE DATABASE "{GRAPH}" TEMPLATE "{template}"'))

        self.fresh()
        asyncio.run(migrated())
        self.patch.setattr("backend.app.ingestion.cli.stage_names", lambda plan: steps)
        choices = ["--ontology-mode", "expand-only", "--corpus", "full", "--where", "local", "--no-cost-limit"] if guided else [
            "--choose-for-me", "--max-cost-usd", 1, *(["--accept-ontologies"] if accept else [])]
        code = self.start("--ontology-folder", self.merged, *choices, *args, ontology=False)
        return code if guided or not approve else self.approving(code)

    @property
    def merged(self) -> Path:
        folder = self.tmp / "ontologies" / "v20260101T000000Z-merge"
        if not folder.exists():
            from backend.app.services.pipeline import run_merge

            made = run_merge(input_ontologies=[DATA / "trials_ontology.zip"], output_root=folder.parent)
            made.rename(folder)
        return folder

    def sql(self, statement: str, name: str = GRAPH) -> Any:
        from sqlalchemy import text

        from backend.app.ingestion.databases import connect

        async def go() -> Any:
            async with connect(_dsn(name)) as con:
                res = await con.execute(text(statement))
                out = res.scalar() if res.returns_rows else None
                await con.commit()
                return out

        return asyncio.run(go())

    def add_document(self, name: str) -> None:
        self.sql("INSERT INTO graphrag.documents (id, document_identifier, title, file_name, file_path, document_hash, "
                 f"status, version) VALUES (gen_random_uuid(), '{name}', '{name}', '{name}', '/{name}', '{name}', 'ACTIVE', 1)")

    def titles(self, name: str = GRAPH) -> str:
        return self.sql("SELECT coalesce(string_agg(title, ' ' ORDER BY title), '') FROM graphrag.documents", name)


@pytest.fixture
def short(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Short]:
    w = Short(tmp_path, monkeypatch)
    yield w
    w.close()


EXPAND = ["expand-ontology"]


@pytest.mark.parametrize("status, message, kind", [
    (429, "You exceeded your current quota: insufficient_quota", "credit"), (401, "Incorrect API key", "key"),
    (503, "overloaded", "outage")])
def test_provider_errors_pause_the_run(short: Short, status: int, message: str, kind: str) -> None:
    """Paused, not failed, with what to do. Continuing asks only for what is missing."""
    refused: list[tuple[str, str]] = []

    def refuse(task: str) -> tuple[int, dict[str, Any]] | None:
        if task != "class_proposal" or short.run_was_paused:
            return None
        refused.append(next(a for a in short.fake.open if a[0] == task))
        return status, {"error": {"message": message}}

    short.run_was_paused = False
    short.fake.before = refuse
    assert short.begin(EXPAND) == 3
    run = short.run()
    assert (run["status"], run["problem"]["kind"]) == ("paused", kind) and "resume" in run["problem"]["message"]
    assert len(refused) == (6 if kind == "outage" else 1)  # 3 checks, two quick tries each
    short.run_was_paused = True
    assert short.ingest("resume") == 0
    assert max((Counter(short.fake.requests) - Counter(refused)).values()) == 1


def test_the_run_pauses_before_its_spending_limit(short: Short, capsys: pytest.CaptureFixture[str]) -> None:
    """Not after it: a limit below the first request sends nothing. Such a limit is
    refused at the start (below the lowest that works) unless started anyway."""
    assert short.begin(EXPAND, "--max-cost-usd", "0.000000001") == 1
    assert "below the lowest that works" in capsys.readouterr().err
    short.fake.probes.clear()  # the refused start's plan probed too; nothing of it was recorded
    assert short.begin(EXPAND, "--max-cost-usd", "0.000000001", "--start-anyway") == 3
    assert short.run()["problem"]["kind"] == "budget" and not short.fake.requests
    assert short.ingest("resume") == 3 and not short.fake.requests
    assert short.ingest("resume", "--max-cost-usd", 1) == 0
    b = short.control("SELECT * FROM budgets")[0]
    charges = short.control("SELECT state, usd, reserved_usd, task, stage FROM charges")
    assert {c["state"] for c in charges} == {"settled"}
    chat = Counter(task for task, _ in short.fake.requests if task != "embeddings")  # those are sent in batches
    # The plan's rate-limit probes are in the ledger too (step `plan`), one per model.
    assert sum(c["stage"] == "plan" for c in charges) == len(short.fake.probes)
    assert Counter(c["task"] for c in charges if c["task"] != "embeddings" and c["stage"] != "plan") == chat
    assert any(c["task"] == "embeddings" for c in charges)
    assert b["held"] == pytest.approx(0, abs=1e-12) and 0 < b["spent"] < b["cap"] == 1
    assert b["spent"] == pytest.approx(sum(c["usd"] for c in charges))
    assert short.ingest("status", short.run()["id"]) == 0
    shown = capsys.readouterr().out
    assert "Estimated cost: $" in shown and "of at most $1.00; estimated $" in shown


def test_a_step_can_have_its_own_limit(short: Short) -> None:
    short.configure(stage_limits_usd={"expand-ontology": 0.000001})
    assert short.begin(EXPAND) == 3
    assert "expand-ontology has used" in short.run()["problem"]["message"] and not short.fake.requests


@pytest.mark.parametrize("choose", [False, True])
def test_the_limit_is_asked_for_in_both_modes(short: Short, choose: bool) -> None:
    """Also when one is saved: that is only the suggested answer."""
    short.configure(max_cost_usd=3)
    asked: list[str] = []
    answers = iter(["none", "much", "2.5"] if choose else ["much", ""])

    def answer(question: str) -> str:
        asked.append(question)
        return "y" if "Start this run" in question else next(answers)

    short.patch.setattr("builtins.input", answer)
    short.patch.setattr("backend.app.ingestion.cli.sys.stdin", SimpleNamespace(isatty=lambda: True))
    short.patch.setattr("backend.app.ingestion.cli.stage_names", lambda plan: [])
    mode = ["--choose-for-me", "--accept-ontologies"] if choose else ["--ontology-mode", "expand-only", "--corpus", "full"]
    assert short.start("--ontology-folder", short.merged, *mode, ontology=False) == 0
    assert "Enter for $3.00" in asked[0] and ("none" in asked[0]) is not choose
    assert short.control("SELECT cap FROM budgets")[0]["cap"] == (2.5 if choose else 3)


def test_a_kill_leaves_the_open_request_uncertain(short: Short, capsys: pytest.CaptureFixture[str]) -> None:
    """Its reservation stays held, the retry has its own, and the user decides."""
    def before(task: str) -> None:
        if task == "class_proposal" and not killed:
            killed.append(task)
            process = short.processes[-1][1]
            short.fake.interrupt(lambda: (process.kill(), process.wait()))

    killed: list[str] = []
    short.fake.before = before
    assert short.begin(EXPAND) == 0
    b = short.control("SELECT * FROM budgets")[0]
    lost = short.control("SELECT * FROM charges WHERE state = 'uncertain'")
    assert [c["task"] for c in lost] == ["class_proposal"]
    assert b["held"] == pytest.approx(lost[0]["reserved_usd"])
    run = short.run()["id"]
    assert short.ingest("resolve", run) == 0 and "at most $" in capsys.readouterr().out
    assert short.ingest("resolve", run, "--charged") == 0
    after = short.control("SELECT * FROM budgets")[0]
    assert after["held"] == 0 and after["spent"] == pytest.approx(b["spent"] + lost[0]["reserved_usd"])
    assert sum(after["stages"].values()) == pytest.approx(after["spent"])


def test_a_model_without_a_price_needs_a_decision(short: Short, capsys: pytest.CaptureFixture[str]) -> None:
    path = short.tmp / "models.yaml"
    models = yaml.safe_load(path.read_text(encoding="utf-8"))
    del models["prices"]["class_proposal"]
    path.write_text(yaml.safe_dump(models), encoding="utf-8")
    assert short.begin(EXPAND) == 1 and "The price of class_proposal" in capsys.readouterr().err
    assert short.begin(EXPAND, guided=True) == 0  # without a limit it may run, and is never shown as free
    assert "expand-ontology: $0.00 ($0.00 to $0.01) + unknown cost" in (said := capsys.readouterr().out)
    sent = sum(task == "class_proposal" for task, _ in short.fake.requests)
    # The plan's rate-limit probe of that model has no known price either, and is counted
    # in the run's total; the step's own line (below) has only the step's requests.
    n = sent + sum(model == "class_proposal" for model in short.fake.probes)
    assert n > 1 and f" + unknown cost for {n} requests (class_proposal); estimated" in said
    short.ingest("status", short.run()["id"])
    said = capsys.readouterr().out
    assert f" + unknown cost for {n} requests (class_proposal), no limit" in said
    assert f"unknown cost  expand-ontology  class_proposal ({sent} calls)" in said
    report = json.loads(next((short.tmp / "out").rglob("cost.json")).read_text(encoding="utf-8"))
    assert report["by_task"]["class_proposal"]["cost_usd"] is None
    assert report["unknown_cost_tasks"] == {"class_proposal": "class_proposal"}


def test_a_run_needs_a_limit_or_the_choice_of_none(short: Short, capsys: pytest.CaptureFixture[str]) -> None:
    def start(*args: Any) -> int:
        return short.start("--ontology-folder", short.merged, "--ontology-mode", "expand-only", "--corpus", "full",
                           *args, ontology=False)

    assert start() == 1 and "--no-cost-limit" in capsys.readouterr().err
    assert start("--dry-run") == 0 and "There is no spending limit." in capsys.readouterr().out
    short.configure(max_cost_usd=3)
    assert start("--dry-run") == 0 and "more than $3.00" in capsys.readouterr().out


@pytest.mark.parametrize("action", ["plan", "start"])
def test_a_prebuilt_build_gets_through_its_plan(world: World, action: str, capsys: pytest.CaptureFixture[str]) -> None:
    """`--build-prebuilt` with the check files in place: `plan` shows the whole plan,
    and `start` records the run. Stopped there, before the first step."""
    from backend.app.prebuilt import catalog

    sources = catalog.load("finance").manifest["build"]["check_sources"]
    for pattern in [*sources["definitions"], *(s["path"] for s in sources["names"])]:
        file = world.tmp / catalog.CHECK_FOLDER / pattern.replace("*", "main")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("name\n", encoding="utf-8")
    worked: list[str] = []

    async def work(_control: Any, run_id: str) -> int:
        worked.append(run_id)
        return 0

    world.patch.setattr("backend.app.ingestion.cli._work", work)
    code = world.ingest(action, "--build-prebuilt", "finance", "--documents", world.documents, "--ontology-mode",
                        "expand-only", "--corpus", "full", "--where", "local", "--max-cost-usd", 8,
                        "--output-dir", world.tmp / "out")
    out = capsys.readouterr().out
    assert code == 0 and "Estimated cost" in out and "review-prebuilt" in out and "more than $8.00" in out
    assert not world.fake.requests and not world.fake.unexpected  # only the rate-limit probes, to the fake
    if action == "plan":
        assert not worked
        return
    run = world.run()
    plan = run["plan"] if isinstance(run["plan"], dict) else json.loads(run["plan"])
    assert worked == [run["id"]] and plan["ontology"]["build"] and plan["ontology_mode"] == "expand-only"
    assert plan["sample"]["files"] == 3 and len(plan["files"]) == 3  # the survey of the documents, not the check files

    # `resume --redo-prebuilt`: only at review-prebuilt; the expansion (the paid part) is not run again.
    assert world.ingest("resume", run["id"], "--redo-prebuilt") == 1 and worked == [run["id"]]
    world.control("UPDATE stages SET status = 'completed' WHERE run_id = :r AND name <> 'save-prebuilt'", r=run["id"])
    world.control("UPDATE stages SET status = 'awaiting user' WHERE run_id = :r AND name = 'review-prebuilt'", r=run["id"])
    world.control("UPDATE runs SET status = 'awaiting user', problem = '{\"kind\": \"review\", \"stage\": "
                  "\"review-prebuilt\"}' WHERE id = :r", r=run["id"])
    assert world.ingest("resume", run["id"], "--redo-prebuilt") == 0 and len(worked) == 2
    left = [r["name"] for r in world.control("SELECT name FROM stages WHERE run_id = :r AND status = 'pending' "
                                              "ORDER BY position", r=run["id"])]
    assert left == ["prebuilt-generalize", "prebuilt-describe", "prebuilt-check", "review-prebuilt", "save-prebuilt"]
    assert not world.control("SELECT 1 FROM approvals WHERE run_id = :r AND kind = 'review-prebuilt'", r=run["id"])


def test_pausing_lets_the_open_reply_arrive(short: Short) -> None:
    def ask_to_pause(task: str) -> None:
        if task == "class_proposal" and not short.run_was_paused:
            short.run_was_paused = True
            short.control("UPDATE runs SET request = 'pause'")
            time.sleep(7)  # the supervisor notices within 5 seconds

    short.run_was_paused = False
    short.fake.before = ask_to_pause
    assert short.begin(EXPAND) == 3 and short.run()["problem"]["kind"] == "request"
    assert short.ingest("resume") == 0
    assert max(Counter(short.fake.requests).values()) == 1


def _machine_allows(world: World, n: int) -> None:
    """The measured machine allows `n` requests at once (the run takes no number
    from config.yaml), so a halving shows."""
    from backend.app.ingestion import concurrency

    world.patch.setattr(concurrency, "machine_now", lambda *a, **k: concurrency.Machine(
        memory_mb=None, cpus=n / concurrency.CALLS_PER_CPU, connections=n, connections_why="this test"))


def test_a_killed_step_halves_the_requests_once(short: Short) -> None:
    """Killed with no sign from the system why: retried once with half the
    requests, then reported as killed for an unknown cause, not as memory."""
    short.configure()
    _machine_allows(short, 8)
    short.on_start = lambda stage, process: process.kill()
    assert short.begin(EXPAND) == 3
    run = short.run()
    assert run["problem"]["kind"] == "killed" and len(short.processes) == 2
    assert "cause is unknown" in run["problem"]["message"]
    assert yaml.safe_load((Path(run["folder"]) / "config.yaml").read_text(encoding="utf-8"))[
        "concurrency"]["class_proposal"] == 4


def test_a_changed_document_or_missing_folder_pauses(short: Short) -> None:
    short.on_start = lambda stage, process: process.kill()
    assert short.begin(EXPAND) == 3
    short.on_start = lambda stage, process: None
    started = len(short.processes)
    moved = short.documents.rename(short.tmp / "unplugged")
    assert short.ingest("resume") == 3 and "not connected" in short.run()["problem"]["message"]
    moved.rename(short.documents)
    (short.documents / "safety_note.txt").write_text("Something else.", encoding="utf-8")
    assert short.ingest("resume") == 3 and "safety_note.txt" in short.run()["problem"]["message"]
    assert len(short.processes) == started


def test_a_killed_supervisor_takes_its_stage_with_it(short: Short) -> None:
    """Nobody else continues while its lease runs; afterwards `resume` repeats
    only the request that was cut off."""
    from backend.app.ingestion.control import IngestError

    def stop_before_working(*_: Any) -> None:
        raise IngestError("only recorded")

    short.configure(lease_seconds=12)
    with pytest.MonkeyPatch.context() as mp:  # record the run, then work on it from another program
        mp.setattr("backend.app.ingestion.cli.Engine", stop_before_working)
        assert short.begin(EXPAND) == 1
    supervisor: list[subprocess.Popen[bytes]] = []
    cut_off: list[tuple[str, str]] = []
    killed: list[int] = []

    def kill(task: str) -> None:
        if task == "class_proposal" and not killed:
            killed.append(1)
            cut_off.extend(short.fake.interrupt(
                lambda: (supervisor[0].kill(), supervisor[0].wait(), time.sleep(1))))  # the stage follows

    short.fake.before = kill
    supervisor.append(subprocess.Popen([sys.executable, "-m", "backend.app.cli", "ingest", "resume"], cwd=ROOT,
                                       stdin=subprocess.DEVNULL))
    supervisor[0].wait(90)
    time.sleep(3)  # the record of what was cut off is complete
    assert cut_off
    asked = len(short.fake.requests)
    assert short.ingest("resume") == 1  # its lease has not ended
    time.sleep(12)
    assert len(short.fake.requests) == asked  # the stage ended with its supervisor
    assert short.ingest("resume") == 0
    assert Counter(short.fake.requests) - Counter(cut_off) == Counter(set(short.fake.requests))


# --- copying, switching, undoing --------------------------------------------

class Killed(BaseException):
    """Stands in for the end of the whole computer: nothing is tidied up."""


def test_publishing_survives_a_kill_before_and_after_every_step(short: Short, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.ingestion import control, databases, engine

    steps = ["copy-database", "publish"]
    places = [(databases, "copy"), (engine.Engine, "remember"), (control.Control, "end_stage"),
              (databases, "switch"), (engine.Engine, "remember")]
    left = [(o, n, when) for o, n in places for when in ("before", "after")]

    def interrupt(owner: Any, name: str, when: str, mp: pytest.MonkeyPatch) -> None:
        real = getattr(owner, name)

        async def dies(*a: Any, **k: Any) -> Any:
            if when == "after":
                await real(*a, **k)
            raise Killed

        async def no_release(*_: Any) -> None:
            pass

        mp.setattr(owner, name, dies)
        mp.setattr(control.Control, "release", no_release)

    first, rest = left[0], left[1:]
    short.configure(lease_seconds=1)
    with pytest.MonkeyPatch.context() as mp:
        interrupt(*first, mp)
        with pytest.raises(Killed):
            short.begin(steps)
    short.add_document("live")  # nothing was copied yet, so this must be in the result
    for place in rest:
        time.sleep(1.2)
        with pytest.MonkeyPatch.context() as mp:
            interrupt(*place, mp)
            with pytest.raises(Killed):
                short.ingest("resume")
        assert short.titles() == "live", place
    time.sleep(1.2)
    assert short.ingest("resume") == 0
    assert short.titles() == "live" and short.chat_status() == "answers"
    assert short.databases() == ["", f"_before_{short.run()['id']}", "_chat", "_control"]


def test_chat_reads_the_old_graph_until_the_switch_and_rollback_returns_it(short: Short, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.ingestion.engine import Engine
    from backend.app.ingestion.stages import Check

    seen: list[str] = []

    async def write(self: Engine) -> Check:
        # what a stage does, without a program of its own
        from sqlalchemy import text

        from backend.app.ingestion.databases import connect

        async with connect(self.work_dsn) as con:
            await con.execute(text("UPDATE graphrag.documents SET title = 'new'"))
            await con.commit()
        async with connect(self.live) as con:
            seen.append((await con.execute(text("SELECT title FROM graphrag.documents"))).scalar_one())
        return Check(True, "written")

    monkeypatch.setattr(Engine, "_copy_for_test", write)
    short.begin([])  # makes the database
    short.add_document("old")
    def again(steps: list[str]) -> int:  # on the same database
        monkeypatch.setattr("backend.app.ingestion.cli.stage_names", lambda plan: steps)
        return short.start("--ontology-folder", short.merged, "--choose-for-me", "--max-cost-usd", 1, ontology=False)

    assert again(["copy-database", "copy-for-test", "publish"]) == 0
    assert seen == ["old"] and short.titles() == "new"
    run = short.run()["id"]
    assert short.titles(f"{GRAPH}_before_{run}") == "old"
    assert short.ingest("rollback", run) == 0 and short.titles() == "old"
    assert short.ingest("rollback", run) == 1  # once is enough
    assert again(["copy-database", "publish"]) == 0
    assert short.databases() == ["", f"_before_{short.run()['id']}", "_chat", "_control"]  # earlier ones are gone


def test_a_change_to_the_live_graph_is_not_undone(short: Short, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.ingestion.engine import Engine
    from backend.app.ingestion.stages import Check

    async def another_command(self: Engine) -> Check:
        from sqlalchemy import text

        from backend.app.ingestion.databases import connect

        async with connect(self.live) as con:
            await con.execute(text("UPDATE graphrag.graph_version_state SET current_value = current_value + 1"))
            await con.commit()
        return Check(True, "")

    monkeypatch.setattr(Engine, "_check_graph", another_command)
    assert short.begin(["copy-database", "check-graph", "publish"]) == 1
    assert "changed by another command" in short.run()["problem"]["message"]
    assert short.ingest("cancel") == 0
    assert short.databases() == ["", "_chat", "_control"] and short.run()["status"] == "cancelled"


def test_a_long_pause_needs_approval_first(short: Short) -> None:
    short.configure(max_pause_seconds=0)
    assert short.begin(["copy-database", "publish"]) == 3
    assert short.run()["problem"]["kind"] == "pause" and short.databases() == ["", "_chat", "_control"]
    assert short.ingest("approve") == 0


def test_a_server_that_cannot_copy_stops_chat_while_writing(short: Short, monkeypatch: pytest.MonkeyPatch) -> None:
    async def no(_: str) -> str:
        return "it is hosted"

    monkeypatch.setattr("backend.app.ingestion.databases.cannot_copy", no)
    seen: list[str] = []
    short.on_start = lambda stage, process: seen.append(stage)
    assert short.begin(["copy-database", "enrich-time", "publish"]) == 1  # no passages: nothing to date
    assert seen and short.chat_status() == "updating"
    assert short.ingest("cancel") == 0 and short.chat_status() == "answers"


# --- reviews ----------------------------------------------------------------

def test_guided_waits_for_the_ontology_and_applies_edits(short: Short) -> None:
    from rdflib import RDF, RDFS, Graph, Literal, URIRef
    from rdflib.namespace import OWL

    assert short.begin(["review-expanded-ontology"], guided=True) == 3
    assert short.run()["status"] == "awaiting user"
    owl = short.merged / "merged.owl"
    g = Graph().parse(owl, format="xml")
    new = URIRef("https://example.org/yegi-test/trials/trials.owl#NEW")
    g.add((new, RDF.type, OWL.Class))
    g.add((new, RDFS.label, Literal("Follow-up visit")))
    g.add((new, RDFS.subClassOf, URIRef("https://example.org/yegi-test/trials/general.owl#TRL0005")))
    g.serialize(owl, format="xml")
    assert short.ingest("approve") == 1 and short.run()["status"] == "awaiting user"  # listed, not applied
    assert short.ingest("approve", "--apply-edits") == 0
    folder = Path(short.run()["state"]["ontology"])
    assert folder != short.merged and str(new) in (folder / "merged.json").read_text(encoding="utf-8")


# --- the test in the working copy: never continued from with other settings ----

TESTED = ["copy-database", "copy-for-test", "test: register-documents", "review-test", "register-documents",
          "check-graph", "publish"]


def _attempts(world: World, name: str) -> int:
    return world.control("SELECT attempts FROM stages WHERE run_id = :r AND name = :n", r=world.run()["id"], n=name)[0][
        "attempts"]


def _before(world: Short) -> int:
    """Documents the graph had before the run (the test database may hold some)."""
    return int(world.sql("SELECT count(*) FROM graphrag.documents", urlparse(DSN).path[1:]))


def _work_documents(world: Short) -> int:
    """Documents the run has added to its working copy so far."""
    from backend.app.ingestion.databases import names

    work = names(GRAPH, world.run()["id"])["work"]
    return int(world.sql("SELECT count(*) FROM graphrag.documents", work)) - _before(world)


def _finished_once(world: Short) -> None:
    """Every document once in the live graph (a document the test database already
    held from the same file is updated, not added twice)."""
    assert world.sql("SELECT count(*) FROM graphrag.documents") == 3
    assert world.sql("SELECT count(DISTINCT file_path) FROM graphrag.documents") == 3


def test_a_rejected_test_is_discarded_and_run_again(short: Short) -> None:
    assert short.begin(TESTED, guided=True) == 3
    assert short.run()["problem"]["stage"] == "review-test" and short.run()["plan"]["test_in_working_copy"]
    assert _work_documents(short) == 2
    assert short.ingest("reject-test") == 3  # run again, and waiting for the review again
    assert short.run()["problem"]["stage"] == "review-test"
    assert _attempts(short, "copy-database") == 2 and _attempts(short, "test: register-documents") == 2
    assert _work_documents(short) == 2  # a fresh copy: the first test's documents are gone, not doubled
    assert any("runs again: you rejected" in e["message"] for e in short.control("SELECT message FROM events"))
    assert short.ingest("approve") == 0
    _finished_once(short)
    assert short.ingest("reject-test") == 1  # only while its review is waiting


def test_choose_for_me_waits_at_the_test_review_and_the_log_says_who_approved(short: Short,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Every review waits for a person, also with CHOOSE FOR ME (only the ontology
    reviews pass alone, with --accept-ontologies). The run log names who approved."""
    assert short.begin(["review-merged-ontology", *TESTED], approve=False) == 3
    run = short.run()
    assert run["problem"]["stage"] == "review-test"
    events = [e["message"] for e in short.control("SELECT message, stage FROM events WHERE run_id = :r", r=run["id"])]
    assert any(m.startswith("passed without a person: --accept-ontologies") for m in events)
    monkeypatch.setenv("YEGI_ACTION_FROM", "browser")  # as the ingestion service marks the browser's commands
    assert short.ingest("approve", run["id"]) == 0
    said = {s["name"]: (s["result"] or {}) for s in short.control(
        "SELECT name, result FROM stages WHERE run_id = :r", r=run["id"])}
    assert "approved by the user, in the browser" in json.dumps(said["review-test"])
    assert "passed without a person" in json.dumps(said["review-merged-ontology"])
    assert any(e["message"] == "approved by the user, in the browser" for e in short.control(
        "SELECT message FROM events WHERE run_id = :r AND stage = 'review-test'", r=run["id"]))


def test_the_log_says_when_claude_code_approved(short: Short) -> None:
    assert short.begin(["review-merged-ontology", *TESTED], approve=False) == 3
    run = short.run()
    assert short.ingest("approve", run["id"], "--claude-code") == 0
    assert [e["message"] for e in short.control("SELECT message FROM events WHERE run_id = :r AND stage = 'review-test' "
                                                "AND kind = 'review'", r=run["id"])] == ["approved by Claude Code, for the user"]


def test_without_accept_ontologies_choose_for_me_waits_at_every_review(short: Short) -> None:
    assert short.begin(["review-merged-ontology"], approve=False, accept=False) == 3
    assert short.run()["problem"]["stage"] == "review-merged-ontology"
    assert short.ingest("approve") == 0
    said = short.control("SELECT result FROM stages WHERE run_id = :r AND name = 'review-merged-ontology'",
                         r=short.run()["id"])[0]["result"]
    assert "a command without a terminal" in json.dumps(said)  # these tests have none: no one is named


def test_a_test_made_with_other_settings_is_never_continued_from(short: Short) -> None:
    assert short.begin(TESTED, guided=True) == 3
    models = Path(short.run()["folder"]) / "models.yaml"
    changed = yaml.safe_load(models.read_text(encoding="utf-8"))
    next(iter(changed["tasks"].values()))["temperature"] = 0.7
    models.write_text(yaml.safe_dump(changed), encoding="utf-8")
    # Approving the old test does not carry over: it runs again and waits for a new review.
    assert short.ingest("approve") == 3
    assert short.run()["problem"]["stage"] == "review-test"
    assert _attempts(short, "copy-database") == 2 and _attempts(short, "test: register-documents") == 2
    assert any("changed after its test" in e["message"] for e in short.control("SELECT message FROM events"))
    assert short.ingest("approve") == 0
    _finished_once(short)


def test_fewer_requests_at_a_time_is_not_another_setting(short: Short) -> None:
    """The engine itself lowers `concurrency` under memory pressure: speed, not results."""
    assert short.begin(TESTED, guided=True) == 3
    path = Path(short.run()["folder"]) / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["concurrency"] = {k: 3 for k in config["concurrency"]}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert short.ingest("approve") == 0
    assert _attempts(short, "copy-database") == 1 and _attempts(short, "test: register-documents") == 1
    _finished_once(short)


def test_a_test_in_a_separate_copy_runs_again_alone(short: Short) -> None:
    """The working copy has nothing of the test, so only the test is repeated."""
    short.configure(test_in_working_copy_from=1.1)
    assert short.begin(TESTED, guided=True) == 3
    assert not short.run()["plan"]["test_in_working_copy"]
    assert short.ingest("reject-test") == 3
    assert _attempts(short, "copy-database") == 1 and _attempts(short, "test: register-documents") == 2
    assert short.ingest("approve") == 0
    _finished_once(short)


def test_guided_never_decides_by_itself(short: Short) -> None:
    assert short.start("--ontology-folder", short.merged, ontology=False) == 1
    assert short.start("--ontology-folder", short.merged, "--choose-for-me", ontology=False) == 1  # no spending limit
    assert short.control("SELECT * FROM runs") == []


def test_one_unfinished_run_at_a_time(short: Short) -> None:
    assert short.begin(["review-expanded-ontology"], guided=True) == 3
    assert short.start("--ontology-folder", short.merged, "--choose-for-me", "--max-cost-usd", 1, ontology=False) == 1
    assert len(short.control("SELECT * FROM runs")) == 1


def test_conversations_must_be_somewhere_else(short: Short, monkeypatch: pytest.MonkeyPatch) -> None:
    for value in ("", _dsn(GRAPH), _dsn(GRAPH + "_nothing")):
        monkeypatch.setenv("CONVERSATIONS_DATABASE_URL", value)
        assert short.start("--choose-for-me", "--max-cost-usd", 1) == 1


def test_the_same_database_is_recognised_at_another_address(
        short: Short, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """With everything `conversation setup` makes in it, so only the address differs."""
    from sqlalchemy.engine import make_url

    from backend.app.ingestion.databases import same_database

    def at(host: str, name: str) -> str:
        return make_url(_dsn(name)).set(host=host).render_as_string(hide_password=False)

    chat = GRAPH + "_chat"
    assert asyncio.run(same_database(at("localhost", chat), at("127.0.0.1", chat)))
    assert not asyncio.run(same_database(at("localhost", chat), at("localhost", GRAPH)))

    monkeypatch.setenv("DATABASE_URL", at("localhost", chat))
    monkeypatch.setenv("CONVERSATIONS_DATABASE_URL", at("127.0.0.1", chat))
    assert short.start("--choose-for-me", "--max-cost-usd", 1) == 1
    assert "are in the graph database" in capsys.readouterr().err


def test_the_subset_is_approved_and_can_be_chosen_again(short: Short) -> None:
    steps = ["preview-subset", "review-subset", "expand-ontology"]
    assert short.begin(steps, "--corpus", "subset", guided=True) == 3
    assert short.run()["problem"]["stage"] == "review-subset"
    before = len(short.fake.requests)
    assert short.ingest("preview-again", "--outlier-sigma", 0.1) == 3
    assert len(short.fake.requests) == before  # everything it needs is saved
    assert short.ingest("approve") == 0
    assert not short.fake.unexpected, short.fake.unexpected[0]
    assert max(_paid(Counter(short.fake.requests)).values()) == 1


def test_a_run_with_only_tables(short: Short) -> None:
    """Killed while the tables are described. A column's new class is approved
    and added before the graph is published."""
    from backend.app.ingestion.cli import stage_names

    short.documents = None
    cut_off: list[tuple[str, str]] = []
    killed: list[str] = []

    def kill(task: str) -> None:
        stage, process = short.processes[-1]
        if task == "table_refine" and not killed:
            killed.append(stage)
            cut_off.extend(short.fake.interrupt(lambda: (process.kill(), process.wait())))

    short.fake.before = kill
    steps = stage_names({
        "documents": None, "tables": "data", "ontology": {"source": "folder"}, "test_run": False, "ontology_mode": "keep",
        "classes_from_tables": True, "corpus": "full"})
    assert short.begin(steps, "--structured-data", DATA / "tables") == 0
    assert killed == ["load-tables"] and not short.fake.unexpected, short.fake.unexpected
    assert max((Counter(short.fake.requests) - Counter(cut_off)).values()) == 1
    assert short.sql('SELECT sum(participants) FROM graphrag."enrollment"') == 240
    assert short.sql("SELECT count(*) FROM graphrag.ontology_classes WHERE label = 'City'") == 1
    assert short.sql("SELECT count(*) FROM graphrag.intelligence_artifacts WHERE artifact_type = 'TableMetadata'") == 2


TABLE_REVIEW = ["copy-database", "load-ontology", "load-tables", "export-table-metadata", "review-table-metadata",
                "apply-table-metadata", "check-graph", "publish"]


def test_guided_waits_for_the_table_metadata_and_applies_only_checked_changes(short: Short) -> None:
    """The metadata is written as one Markdown file per table and the run waits.
    A change that does not check out is refused; a change is used only with
    --apply-edits; then it is in the graph that is published."""
    short.documents = None
    assert short.begin(TABLE_REVIEW, "--structured-data", DATA / "tables", guided=True) == 3
    run = short.run()
    assert run["problem"]["stage"] == "review-table-metadata"
    folder = Path(run["folder"]) / "table-metadata"
    files = {p.name: p for p in folder.glob("*.md")}
    assert sorted(files) == ["enrollment.md", "sites.md"]
    md = files["enrollment.md"]
    original = md.read_text(encoding="utf-8")
    columns = original.index("## Columns")
    first = original.index("| `", columns)
    name_end = original.index("`", first + 3)
    md.write_text(original[:first + 3] + "no_such_column" + original[name_end:], encoding="utf-8")
    assert short.ingest("approve", run["id"], "--apply-edits") != 0  # column names are fixed by the loaded table
    assert short.run()["status"] == "awaiting user"

    head, _, rest = original.partition("## Description\n\n")
    old, sep, tail = rest.partition("\n\n## Columns")
    md.write_text(head + "## Description\n\nEdited by the reviewer." + sep + tail, encoding="utf-8")
    assert short.ingest("approve", run["id"]) != 0  # changed, but not confirmed: nothing approved
    assert short.run()["status"] == "awaiting user"
    assert short.ingest("approve", run["id"], "--apply-edits") == 0
    assert short.run()["status"] == "completed"
    stages = {s["name"]: s["status"] for s in short.control(
        "SELECT name, status FROM stages WHERE run_id = :r", r=run["id"])}
    assert stages["apply-table-metadata"] == "completed"
    assert short.sql("SELECT extra_metadata->>'description' FROM graphrag.intelligence_artifacts "
                     "WHERE artifact_type = 'TableMetadata' AND title = 'enrollment' AND status = 'ACTIVE'") == (
        "Edited by the reviewer.")
    assert short.sql("SELECT extra_metadata->>'description' FROM graphrag.intelligence_artifacts "
                     "WHERE artifact_type = 'TableMetadata' AND title = 'sites' AND status = 'ACTIVE'") != (
        "Edited by the reviewer.")
    # Only the changed file was imported: the other table is not marked as edited.
    assert short.sql("SELECT coalesce(extra_metadata->>'edited', 'false') FROM graphrag.intelligence_artifacts "
                     "WHERE artifact_type = 'TableMetadata' AND title = 'sites' AND status = 'ACTIVE'") == "false"


def test_table_metadata_approved_unchanged_applies_nothing(short: Short) -> None:
    short.documents = None
    assert short.begin(TABLE_REVIEW, "--structured-data", DATA / "tables", guided=True) == 3
    run = short.run()
    assert short.ingest("approve", run["id"]) == 0
    stages = {s["name"]: s["status"] for s in short.control(
        "SELECT name, status FROM stages WHERE run_id = :r", r=run["id"])}
    assert stages["apply-table-metadata"] == "skipped" and short.run()["status"] == "completed"


def test_a_step_killed_for_memory_says_so_when_the_container_counts_it(short: Short) -> None:
    """The container's own count of out-of-memory kills is the evidence."""
    from backend.app.ingestion import machine

    group = machine.Container(1 << 30, 1 << 20, None, 0, "v2")
    kills = iter([0, 1, 1, 2])  # before the first try, after it, before the second, after it
    short.patch.setattr(machine, "container", lambda *a, **k: group)
    short.patch.setattr(machine, "oom_kills", lambda g: next(kills))
    short.patch.setattr(machine, "memory_in_use", lambda g: (0.1, 1 << 30))
    short.configure()
    short.on_start = lambda stage, process: process.kill()
    assert short.begin(EXPAND) == 3
    run = short.run()
    assert run["problem"]["kind"] == "memory" and "1,024 MB" in run["problem"]["message"]
    assert len(short.processes) == 2  # once more with half the requests, as before


def test_memory_nearly_full_stops_the_step_before_it_is_killed(short: Short) -> None:
    """At 90% the step is asked to stop and the run pauses with half the
    requests for later; at normal memory `resume` finishes."""
    from backend.app.ingestion import machine

    short.configure()
    _machine_allows(short, 8)
    full = {"share": 0.95}
    short.patch.setattr(machine, "memory_in_use", lambda g: (full["share"], 1 << 30))
    assert short.begin(EXPAND) == 3
    run = short.run()
    assert run["problem"]["kind"] == "memory" and "95%" in run["problem"]["message"], run["problem"]
    assert len(short.processes) == 1  # no retry: the system is still short of memory
    assert yaml.safe_load((Path(run["folder"]) / "config.yaml").read_text(encoding="utf-8"))[
        "concurrency"]["class_proposal"] == 4
    full["share"] = 0.2
    assert short.ingest("resume") == 0, short.run()["problem"]


def test_work_waiting_for_memory_halves_the_requests(short: Short) -> None:
    """cgroup v2's memory pressure above `stall_avg10` counts as 80% full, even
    when less memory is in use; the run goes on."""
    from backend.app.ingestion import machine

    short.configure(memory_pressure={"slow_at": 0.8, "pause_at": 0.9, "stall_avg10": 10})
    _machine_allows(short, 8)
    short.patch.setattr(machine, "memory_in_use", lambda g: (0.3, 1 << 30))
    short.patch.setattr(machine, "stall", lambda g: 25.0)
    assert short.begin(EXPAND) == 0, short.run()["problem"]
    run = short.run()
    assert yaml.safe_load((Path(run["folder"]) / "config.yaml").read_text(encoding="utf-8"))[
        "concurrency"]["class_proposal"] == 4
    warned = [e["message"] for e in short.control("SELECT * FROM events WHERE kind = 'warning'")]
    assert any("waited for memory 25%" in w for w in warned), warned
    assert run["state"]["memory_seen"] == {"share": 0.3, "stall": 25.0}


def test_a_folder_on_another_drive_is_not_the_same_folder(short: Short) -> None:
    """An unplugged drive often leaves its empty mount folder, or another folder
    with the same name: neither is read as the corpus."""
    short.on_start = lambda stage, process: process.kill()
    assert short.begin(EXPAND) == 3
    short.on_start = lambda stage, process: None
    started = len(short.processes)
    moved = short.documents.rename(short.tmp / "unplugged")
    short.documents.mkdir()
    (short.documents / "other.txt").write_text("Not the corpus.", encoding="utf-8")
    assert short.ingest("resume") == 3 and "not connected" in short.run()["problem"]["message"]
    assert len(short.processes) == started
    shutil.rmtree(short.documents)
    moved.rename(short.documents)
    assert short.ingest("resume") == 0, short.run()["problem"]


@pytest.mark.skipif(sys.platform == "win32", reason="links need extra rights on Windows")
def test_links_never_lead_outside_the_approved_folders(short: Short) -> None:
    """A link out of the folder is listed and left alone; one re-pointed outside
    during the run pauses it before any step reads it."""
    secret = short.tmp / "private"
    secret.mkdir()
    (secret / "diary.txt").write_text("Private notes that must never be read.", encoding="utf-8")
    (short.documents / "diary.txt").symlink_to(secret / "diary.txt")
    inner = short.documents / "again.txt"
    inner.symlink_to(next(p for p in sorted(short.documents.glob("*.txt")) if not p.is_symlink()))
    short.on_start = lambda stage, process: process.kill()
    assert short.begin(EXPAND) == 3
    items = {i["path"]: i for i in short.control("SELECT * FROM items")}
    assert items["diary.txt"]["status"] == "outside" and items["again.txt"]["status"] == "eligible"
    short.on_start = lambda stage, process: None
    started = len(short.processes)
    inner.unlink()
    inner.symlink_to(secret / "diary.txt")
    assert short.ingest("resume") == 3 and "again.txt" in short.run()["problem"]["message"]
    assert len(short.processes) == started


def _large_pdf(path: Path, text: str, size: int) -> None:
    """A one-page PDF of `text`, made `size` bytes long by an image that is never
    drawn: the bulk of a real PDF is its pictures, which reading the text skips.
    Written in pieces, so making it needs no memory either."""
    lines = [ln.replace("(", "[").replace(")", "]") for ln in text.splitlines() if ln.strip()]
    content = ("BT /F1 11 Tf 14 TL 60 740 Td " + " ".join(f"({ln}) Tj T*" for ln in lines) + " ET").encode("latin-1")
    side = int((size - 2000) ** 0.5)
    with path.open("wb") as out:
        offsets: list[int] = []

        def obj(body: bytes, stream: int = 0) -> None:
            offsets.append(out.tell())
            out.write(b"%d 0 obj\n" % len(offsets) + body)
            if stream:
                out.write(b"\nstream\n")
                left = stream
                while left:
                    piece = os.urandom(min(left, 1 << 22))
                    out.write(piece)
                    left -= len(piece)
                out.write(b"\nendstream")
            out.write(b"\nendobj\n")

        out.write(b"%PDF-1.4\n")
        obj(b"<< /Type /Catalog /Pages 2 0 R >>")
        obj(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
        obj(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >> >>")
        obj(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content))
        obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        obj(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray /BitsPerComponent 8 "
            b"/Length %d >>" % (side, side, side * side), stream=side * side)
        xref = out.tell()
        out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(offsets) + 1))
        out.write(b"".join(b"%010d 00000 n \n" % o for o in offsets))
        out.write(b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(offsets) + 1, xref))


@pytest.mark.skipif(os.environ.get("YEGI_MEMORY_LIMIT_TEST") != "1",
                    reason="runs in CI inside a memory limit (systemd-run); set YEGI_MEMORY_LIMIT_TEST=1 there")
def test_a_corpus_larger_than_memory_completes(world: World) -> None:
    """The whole run, in a container-like memory limit, on documents that
    together are larger than that limit."""
    from backend.app.ingestion import machine

    group = machine.container()
    assert group is not None and group.memory_limit and group.memory_limit <= 4 << 30, "no memory limit is set"
    shutil.rmtree(world.documents)
    world.documents.mkdir()
    texts = sorted((DATA / "texts").glob("*.txt"))
    for t in texts:
        _large_pdf(world.documents / (t.stem + ".pdf"), t.read_text(encoding="utf-8"),
                   int(1.1 * group.memory_limit / len(texts)) + 1)
    assert sum(p.stat().st_size for p in world.documents.iterdir()) > group.memory_limit
    # A real corpus is on disk before a run starts. The PDFs just written are
    # still dirty pages of this group, which count as in use (they cannot be
    # dropped until written), so the readiness check would see them.
    os.sync()
    highest, done = [0], threading.Event()

    def watch() -> None:  # the working set the run is judged by, as the engine reads it
        while not done.wait(0.5):
            highest[0] = max(highest[0], machine.memory_used(group) or 0)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        assert world.alone() == 0, world.run()["problem"]
    finally:
        done.set()
        watcher.join()
    assert not world.fake.unexpected, world.fake.unexpected[0]
    assert world.graph()["documents"] == 3 and machine.oom_kills(group) == group.oom_kills
    run = world.run()
    seen = run["state"].get("memory_seen") or {}
    warned = [e["message"] for e in world.control("SELECT * FROM events WHERE kind = 'warning'") if "memory" in e["message"]]
    peak = machine._int(machine._read(group.memory_file.parent / "memory.peak")) if group.memory_file else None
    print(f"\nlimit {group.memory_limit >> 20} MB, corpus "
          f"{sum(p.stat().st_size for p in world.documents.iterdir()) >> 20} MB; the engine saw at most "
          f"{seen.get('share', 0):.0%} in use and a stall of {seen.get('stall', 0):.1f}% (some avg10); "
          f"memory warnings or pauses: {warned or 'none'}; sampled every 0.5 s from the test: "
          f"{highest[0] >> 20} MB ({highest[0] / group.memory_limit:.0%}); peak with all file cache "
          f"{peak >> 20 if peak else 'unknown'} MB")


def test_a_folder_mounted_again_continues_only_when_accepted(short: Short) -> None:
    """Only the device number changes, as when a network share or a Docker
    Desktop folder is mounted again: the run pauses and names --accept-folder,
    which continues it; with a known file changed, it is refused."""
    from backend.app.ingestion.cli import FAILED

    short.on_start = lambda stage, process: process.kill()
    assert short.begin(EXPAND) == 3
    short.on_start = lambda stage, process: None
    started = len(short.processes)
    short.control("UPDATE runs SET plan = jsonb_set(plan, '{sources,documents,device}', "
                  "to_jsonb((plan #>> '{sources,documents,device}')::bigint + 1))")
    assert short.ingest("resume") == 3
    assert "--accept-folder" in short.run()["problem"]["message"] and len(short.processes) == started
    known = short.documents / short.run()["plan"]["sources"]["documents"]["known"][0]["path"]
    original = known.read_bytes()
    known.write_bytes(original[::-1])  # same size, other content
    assert short.ingest("resume", "--accept-folder") == FAILED and len(short.processes) == started
    known.write_bytes(original)
    assert short.ingest("resume", "--accept-folder") == 0, short.run()["problem"]
    assert any("accepted on another device" in e["message"] for e in short.control("SELECT * FROM events"))
