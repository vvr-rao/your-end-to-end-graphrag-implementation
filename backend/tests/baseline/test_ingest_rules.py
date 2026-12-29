"""The choices of a run, the estimate of its documents, and the journal of
replies. No database, so this runs on every system."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from backend.app.ingestion import inputs
from backend.app.ingestion.cli import add_parser
from backend.app.ingestion.control import IngestError
from backend.app.ingestion import rules
from backend.app.ingestion.rules import Choices, Facts, decide, large_ontology
from backend.app.ingestion.stages import stage_names
from backend.app.services import supervised
from backend.tests.baseline.support import DATA, ROOT, check_snapshot

SHIPPED = yaml.safe_load((ROOT / "config" / "config.example.yaml").read_text(encoding="utf-8"))
AUTO, ASK = "choose-for-me", "guided"


def choose(mode: str = AUTO, told: Choices | None = None, saved: str | None = None, **facts: Any):
    settings = {**SHIPPED, "ingestion": {**SHIPPED["ingestion"], "ontology_mode": saved}}
    return decide(mode, Facts(**{"documents": 10, "tokens_high": 1000, **facts}), told or Choices(), settings)


@pytest.mark.parametrize("documents, tokens, corpus", [
    (50, 2_000_000, "full"), (51, 10, "subset"), (3, 2_000_001, "subset"), (1, 1, "full")])
def test_choose_for_me_by_size(documents: int, tokens: int, corpus: str) -> None:
    v = choose(documents=documents, tokens_high=tokens).values
    assert (v["ontology_mode"], v["corpus"]) == ("expand-only", corpus)


def test_prune_expand_is_never_chosen_by_a_rule() -> None:
    for documents in (1, 50, 51, 5000):
        for tokens in (1, 10**9):
            for classes in (None, 10, 10**6):
                d = choose(documents=documents, tokens_high=tokens, source_classes=classes)
                assert d.values["ontology_mode"] == "expand-only"


def test_this_run_comes_before_the_settings_and_those_before_the_rules() -> None:
    d = choose(saved="keep", documents=500)
    assert d.values["ontology_mode"] == "keep" and d.record[0]["source"] == "settings"
    assert d.values["corpus"] == "full"  # never a sample unless the user says so
    d = choose(told=Choices(ontology_mode="keep"), saved="expand-only")
    assert d.values["ontology_mode"] == "keep" and d.record[0]["source"] == "this run"
    assert choose(saved="expand-only", documents=500).values["corpus"] == "subset"
    with pytest.raises(ValueError):
        choose(saved="something")


def test_guided_asks_both_questions_and_decides_neither() -> None:
    here = rules.LOCAL
    d = choose(ASK)
    assert d.questions == ["ontology_mode", "corpus", "where"] and "corpus" not in d.values
    assert choose(ASK, Choices(ontology_mode="keep", where=here)).questions == []
    d = choose(ASK, Choices(ontology_mode="prune-expand", corpus="subset", where=here))
    assert d.questions == ["confirm_prune_from_subset"]
    assert not choose(ASK, Choices("prune-expand", "subset", subset_with_prune_confirmed=True, where=here)).questions
    assert choose(ASK, Choices("prune-expand", "subset")).questions == ["confirm_prune_from_subset", "where"]


def test_choose_for_me_never_prunes() -> None:
    """Point 7 of M9: a saved prune-expand becomes expand-only (and says why); a
    prune-expand typed for this run is refused, with GUIDED named."""
    d = choose(saved="prune-expand", documents=500)
    assert d.values["ontology_mode"] == "expand-only" and "never removes classes" in d.record[0]["why"]
    with pytest.raises(ValueError, match="GUIDED"):
        choose(told=Choices("prune-expand", "subset"))


def test_step_11_where_the_graph_is_used() -> None:
    """GUIDED asks; CHOOSE FOR ME says this computer only (publishing is the user's decision)."""
    assert "where" in choose(ASK).questions
    d = choose()
    assert d.values["where"] == rules.LOCAL and d.record[-1]["source"] == "rule"
    d = choose(ASK, Choices(ontology_mode="keep", where=rules.SERVER))
    assert d.values["where"] == rules.SERVER and not d.questions
    assert choose(ASK, Choices(where=rules.SERVER), documents=0).values["where"] == rules.SERVER  # no documents too
    with pytest.raises(ValueError):
        choose(told=Choices(where="the moon"))


def test_pdf_tables_are_off_and_mined_only_for_financial_documents() -> None:
    assert not choose(pdfs=3, financial=True).values["pdf_tables"]
    on = Choices(pdf_tables=True)
    assert choose(told=on, pdfs=3).values["table_mining"] is False
    assert choose(told=on, pdfs=3, financial=True).values["table_mining"] is True
    assert choose(told=on, pdfs=0, financial=True).values["pdf_tables"] is False


def test_only_tables_skips_every_step_without_input() -> None:
    d = choose(documents=0, tokens_high=0, tables=2)
    plan = {"documents": None, "tables": "data", "ontology": {"source": "files"}, "test_run": False, **d.values}
    assert stage_names(plan) == [
        "merge", "review-merged-ontology", "copy-database", "load-ontology", "load-tables", "add-table-classes",
        "review-table-classes", "load-table-classes", "relink-tables", "mine-aliases", "graph-stats", "check-graph",
        "publish"]
    kept = choose(told=Choices("keep"), documents=0, tokens_high=0, tables=2)
    assert "add-table-classes" not in stage_names(plan | kept.values)


def test_guided_reviews_the_table_metadata_before_classes_are_added() -> None:
    d = choose(documents=0, tokens_high=0, tables=2)
    plan = {"documents": None, "tables": "data", "ontology": {"source": "files"}, "test_run": False, **d.values}
    names = stage_names(plan | {"mode": "guided"})
    at = names.index("load-tables")
    assert names[at + 1:at + 5] == ["export-table-metadata", "review-table-metadata", "apply-table-metadata",
                                    "add-table-classes"]
    assert "review-table-metadata" not in stage_names(plan | {"mode": "choose-for-me"})
    assert "review-table-metadata" not in stage_names(plan | {"mode": "guided", "tables": None, "documents": "d"})


def test_steps_for_documents_and_tables() -> None:
    plan = {"documents": "docs", "tables": "data", "ontology": {"source": "files"}, "test_run": True, "testset": "q.json",
            **choose(documents=60).values}
    check_snapshot("ingest_steps", stage_names(plan))


@pytest.mark.parametrize("classes, quota, warned", [
    (2000, None, False), (2001, None, True), (1000, 60_000_000, False), (1001, 60_000_000, True), (None, 1, False)])
def test_large_ontology_warning(classes: int | None, quota: int | None, warned: bool) -> None:
    assert bool(large_ontology(Facts(source_classes=classes, quota_bytes=quota), SHIPPED["choose_for_me"])) is warned


def test_files_that_cannot_be_used_are_listed(tmp_path: Path) -> None:
    folder = tmp_path / "my documents"
    shutil.copytree(DATA / "bad", folder)
    shutil.copytree(DATA / "texts", folder / "sub")
    (folder / "empty.txt").write_text("", encoding="utf-8")
    items = inputs.scan(folder)
    assert {i["path"]: i["status"] for i in items} == {
        "broken.pdf": "unreadable", "letter.docx": "unsupported", "locked.pdf": "unreadable", "empty.txt": "unreadable",
        "sub/company_profile.txt": "eligible", "sub/safety_note.txt": "eligible", "sub/trial_report.txt": "eligible"}
    assert inputs.totals(items)["documents"] == 3
    assert inputs.changed(folder, items) == []
    (folder / "sub" / "safety_note.txt").write_text("other", encoding="utf-8")
    (folder / "sub" / "trial_report.txt").unlink()
    assert inputs.changed(folder, items) == ["sub/safety_note.txt", "sub/trial_report.txt"]
    with pytest.raises(IngestError, match="not connected"):
        inputs.scan(tmp_path / "gone")


def test_a_new_date_alone_is_not_a_change(tmp_path: Path) -> None:
    shutil.copytree(DATA / "texts", tmp_path / "d")
    items = inputs.scan(tmp_path / "d")
    for f in (tmp_path / "d").iterdir():
        os.utime(f, (1, 1))
    assert inputs.changed(tmp_path / "d", items) == []


def test_only_the_listed_documents_are_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.services.ontology_io import iter_documents
    from backend.app.services.table_extract import _find_pdfs

    shutil.copytree(DATA / "pdfs", tmp_path / "d" / "sub")
    shutil.copy(DATA / "texts" / "safety_note.txt", tmp_path / "d")
    (tmp_path / "list.json").write_text('["sub/follow_up.pdf"]', encoding="utf-8")
    assert len(list(iter_documents(tmp_path / "d"))) == 3
    monkeypatch.setenv("YEGI_DOCUMENT_LIST", str(tmp_path / "list.json"))
    assert [p.name for p in iter_documents(tmp_path / "d")] == ["follow_up.pdf"]
    assert [p.name for p in _find_pdfs(tmp_path / "d")] == ["follow_up.pdf"]


# --- the journal ------------------------------------------------------------

@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("YEGI_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(supervised, "_journals", {})
    monkeypatch.setattr(supervised, "_State", type("_State", (), {
        "waiting": 0, "parked": 0, "limit": None, "asked": 0, "lowered_at": 0.0, "last_success": 0.0, "stopping": False}))
    monkeypatch.setenv("YEGI_OUTAGE_WAIT_SECONDS", "0")
    return tmp_path


class Provider:
    """Answers with a counter, or raises what it is told to first."""

    def __init__(self, *errors: BaseException) -> None:
        self.errors, self.sent = list(errors), 0

    async def ask(self, text: str, max_tokens: int = 1) -> str:
        async def send() -> str:
            self.sent += 1
            if self.errors:
                raise self.errors.pop(0)
            return f"reply {self.sent}"

        return await supervised.paid_call({"task": "t", "user": text, "max_tokens": max_tokens}, send,
                                          pack=lambda r: {"text": r}, unpack=lambda s: s["text"])


def restart() -> None:
    supervised._journals.clear()


async def test_a_restarted_program_gets_the_replies_it_already_had(run_dir: Path) -> None:
    p = Provider()
    first = [await p.ask("a"), await p.ask("a"), await p.ask("b")]
    assert p.sent == 3  # asking twice in one program is asking twice
    restart()
    assert [await p.ask("a"), await p.ask("a"), await p.ask("b")] == first and p.sent == 3
    assert await p.ask("a") == "reply 4" and await p.ask("a", max_tokens=2) == "reply 5"


async def test_a_line_cut_off_by_a_kill_is_asked_for_again(run_dir: Path) -> None:
    p = Provider()
    await p.ask("a")
    await p.ask("b")
    path = run_dir / "replies.jsonl"
    path.write_bytes(path.read_bytes()[:-5])
    restart()
    assert await p.ask("a") == "reply 1" and await p.ask("b") == "reply 3"
    restart()
    assert await p.ask("b") == "reply 3"


async def test_without_a_run_nothing_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    p = Provider()
    assert [await p.ask("a"), await p.ask("a")] == ["reply 1", "reply 2"]
    assert list(tmp_path.iterdir()) == []


async def test_unusable_replies_are_dropped_before_a_failed_stage_runs_again(run_dir: Path) -> None:
    rows = {"good": '{"a": 1}', "plain": "An answer.", "broken": '{"a": 1', "empty": " ", "fenced": '```json\n{"a": 1}\n```'}
    supervised.journal().save([{"hash": k, "stage": "s", "reply": {"text": v}}
                               for k, v in rows.items()]
                              + [{"hash": "cut", "stage": "s", "reply": {
                                  "text": "An answer that", "finish_reason": "length"}},
                                 {"hash": "vector", "stage": "s", "reply": {"vector": ""}}])
    assert supervised.forget_unusable_replies(run_dir) == 3
    restart()
    assert set(supervised.journal().places) - {""} == {"good", "plain", "fenced", "vector"}


async def test_vectors_are_asked_for_once_whatever_the_batches(run_dir: Path) -> None:
    sent: list[list[str]] = []

    async def send(texts: list[str]) -> Any:
        sent.append(texts)
        return SimpleNamespace(vectors=[[float(len(t)), 0.5] for t in texts], prompt_tokens=7, cost_usd=0.1)

    ask = {"provider": "p", "model": "m", "dim": 2}
    assert await supervised.embed_texts(ask, ["a", "bb", "a"], send) == ([[1.0, 0.5], [2.0, 0.5], [1.0, 0.5]], 7)
    restart()
    assert await supervised.embed_texts(ask, ["ccc", "bb"], send) == ([[3.0, 0.5], [2.0, 0.5]], 7)
    assert await supervised.embed_texts(ask, ["a"], send) == ([[1.0, 0.5]], 0)
    assert sent == [["a", "bb"], ["ccc"]]


# --- errors that stop a program ---------------------------------------------

def provider_error(status: int, message: str = "no", headers: dict[str, str] | None = None) -> Exception:
    import httpx
    import openai

    response = httpx.Response(status, headers=headers, request=httpx.Request("POST", "http://x"))
    return openai.APIStatusError(message, response=response, body=None)


class Stopped(BaseException):
    pass


@pytest.fixture
def stopped(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    kinds: list[str] = []

    def stop(kind: str, message: str, detail: str = "") -> None:
        kinds.append(kind)
        raise Stopped

    monkeypatch.setattr(supervised, "stop_program", stop)
    return kinds


@pytest.mark.parametrize("error, kind", [
    (provider_error(402), "credit"), (provider_error(429, "insufficient_quota"), "credit"),
    (provider_error(400, "Your credit balance is too low"), "credit"), (provider_error(401), "key"),
    (provider_error(403), "key"), (provider_error(404), "model")])
async def test_no_second_request_when_none_can_succeed(run_dir: Path, stopped: list[str], error: Exception, kind: str) -> None:
    p = Provider(error)
    with pytest.raises(Stopped):
        await p.ask("a")
    assert stopped == [kind] and p.sent == 1


async def test_an_outage_is_waited_out_then_reported(run_dir: Path, stopped: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YEGI_OUTAGE_CHECKS", "3")
    p = Provider(*[provider_error(503)] * 3)
    assert await p.ask("a") == "reply 4"
    p = Provider(*[provider_error(503)] * 4)
    with pytest.raises(Stopped):
        await p.ask("b")
    assert stopped == ["outage"] and p.sent == 4


async def test_rate_limits_lower_the_number_of_requests(run_dir: Path, stopped: list[str]) -> None:
    at_once: list[int] = []

    class Busy(Provider):
        async def ask(self, text: str, max_tokens: int = 1) -> str:
            async def send() -> str:
                self.sent += 1
                refused = self.sent <= 8
                await asyncio.sleep(0.01)
                if refused:
                    raise provider_error(429)
                at_once.append(supervised._State.waiting)
                return "ok"

            return await supervised.paid_call({"user": text}, send, pack=lambda r: {"text": r},
                                              unpack=lambda s: s["text"])

    p = Busy()
    assert await asyncio.gather(*[p.ask(str(i)) for i in range(8)]) == ["ok"] * 8
    assert max(at_once) <= supervised._State.limit <= 4 and p.sent == 16 and not stopped


async def test_one_bad_request_does_not_stop_the_others(run_dir: Path, stopped: list[str]) -> None:
    with pytest.raises(Exception, match="too long"):
        await Provider(provider_error(400, "the prompt is too long")).ask("a")
    assert not stopped


def test_credit_errors_are_not_retried_and_retry_after_is_followed() -> None:
    from backend.app.services import retry_policy

    assert retry_policy.is_retryable(provider_error(429))
    assert not retry_policy.is_retryable(provider_error(429, "Error code: 429 - insufficient_quota"))
    assert retry_policy.retry_after(provider_error(429, headers={"retry-after": "7"})) == 7
    assert retry_policy.retry_after(provider_error(429, headers={"retry-after": "9999"})) == 120
    assert retry_policy.retry_after(provider_error(429, headers={"retry-after": "Fri, 1 Jan"})) == 0
    assert retry_policy.retry_after(None) == 0


def test_a_stage_ends_with_the_program_that_started_it(tmp_path: Path) -> None:
    """On every system: closing its input is what the stage notices."""
    code = ("import time\nfrom backend.app.services import supervised\nsupervised.end_with_parent()\n"
            "print('ready', flush=True)\ntime.sleep(60)")
    for farewell in (b"", b"s"):  # gone, or asked to stop with no reply outstanding
        p = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env=os.environ | {"YEGI_SUPERVISED": "1"},
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert p.stdout.readline().strip() == b"ready"
        p.stdin.write(farewell)
        p.stdin.flush()
        if not farewell:
            p.stdin.close()
        assert p.wait(20) == supervised.EXIT_STOPPED
        p.stdout.close()


def test_reports_add_up_and_need_a_run(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    supervised.report(a=1)
    supervised.report(b={"p": Path("x")})
    assert json.loads((run_dir / "report.json").read_text(encoding="utf-8")) == {"a": 1, "b": {"p": "x"}}
    monkeypatch.delenv("YEGI_RUN_DIR")
    supervised.report(c=1)


def test_actions_and_flags() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    for line in ("status", "resume --max-cost-usd 5", "approve --apply-edits", "pause", "cancel", "rollback r1",
                 "preview-again --outlier-sigma 1.5", "resolve r1 --not-charged", "resume --no-cost-limit", "start --core-only --documents d --choose-for-me --max-cost-usd 1"):
        assert parser.parse_args(["ingest", *line.split()]).func
