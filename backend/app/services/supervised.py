"""What a pipeline command does differently when `cli ingest` runs it.

`cli ingest` starts every stage as a separate program with YEGI_RUN_DIR set.
Nothing here is active without it. A supervised program

* saves each paid reply in the run's journal as soon as it arrives, and answers
  the same request in the same run from there, so a killed stage does not pay
  twice. The journal is recovery state, not a cache: it is never shared between
  runs, changes no cache key, and is deleted after publishing;
* stops at once, before saving anything further, when no call can succeed (bad
  key, no credit, model gone) or the provider stays unreachable. Replies already
  being written are still received and saved;
* sends fewer requests at a time after repeated rate limits, and more again
  once requests get through (chat requests also do this in the router,
  per model: services/rate_gate.py);
* ends when the program that started it is gone.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import sys
import threading
import time
from array import array
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx

from backend.app.core.files import atomic_write_json

JOURNAL = "replies.jsonl"
PROBLEM = "problem.json"
REPORT = "report.json"
EXIT_STOPPED = 75  # stopped on purpose; problem.json says why

# Wait this long for replies that are still being written when a program stops.
_DRAIN_SECONDS = 180


def _run_dir() -> Path | None:
    value = os.environ.get("YEGI_RUN_DIR")
    return Path(value) if value else None


def running() -> bool:
    """Whether `cli ingest` started this program."""
    return _run_dir() is not None


def stopping() -> bool:
    return _State.stopping


@contextlib.contextmanager
def parked() -> Iterator[None]:
    """For a request that has not been sent yet: nobody waits for its reply."""
    _State.parked += 1
    try:
        yield
    finally:
        _State.parked -= 1


@contextlib.contextmanager
def open_request() -> Iterator[None]:
    """For a paid request outside `paid_call`: its reply is waited for before the program stops."""
    _State.waiting += 1
    try:
        yield
    finally:
        _State.waiting -= 1


async def stop_with_worker() -> None:
    """A program we started has stopped: so do we, after our own open requests.
    Either it said why in problem.json, or we had asked it to."""
    path = _run_dir() / PROBLEM  # type: ignore[operator]
    if path.exists():
        said = json.loads(path.read_text(encoding="utf-8"))
        await stop_after_open_requests(said["kind"], said["message"], said.get("detail", ""))
    await asyncio.Event().wait()


def document_list() -> set[str] | None:
    """The files this run may read, as paths under the documents folder."""
    value = os.environ.get("YEGI_DOCUMENT_LIST")
    return set(json.loads(Path(value).read_text(encoding="utf-8"))) if value else None


def source_roots() -> list[Path]:
    """The folders the run's files may lead into (empty: no rule)."""
    value = os.environ.get("YEGI_SOURCE_ROOTS")
    return [Path(r) for r in json.loads(value)] if value else []


def report(**figures: Any) -> None:
    """What a command did, for the checks after it. Each call adds to the file."""
    folder = _run_dir()
    if folder is None:
        return
    path = folder / REPORT
    before = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    atomic_write_json(path, before | json.loads(json.dumps(figures, default=str)))


# --- journal ----------------------------------------------------------------

def request_hash(request: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class Journal:
    """One JSON line per reply. Only places in the file are kept in memory.

    The same request can be sent more than once in a run (a second try after an
    unusable reply), so the n-th time a program asks, it gets the n-th saved
    reply: it goes the same way as the program that was killed."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.places: dict[str, list[int]] = {}
        self.asked: dict[str, int] = {}
        self._lock = threading.Lock()
        path.touch()
        with path.open("rb") as fh:
            at = 0
            for line in fh:
                if not line.endswith(b"\n"):  # cut off by a kill
                    break
                self.places.setdefault(json.loads(line)["hash"], []).append(at)
                at += len(line)
        if at < path.stat().st_size:
            with path.open("r+b") as fh:
                fh.truncate(at)

    def saved(self, key: str) -> dict[str, Any] | None:
        n = self.asked.get(key, 0)
        self.asked[key] = n + 1
        places = self.places.get(key, [])
        if n >= len(places):
            return None
        return self._read(places[n])

    def first(self, key: str) -> dict[str, Any] | None:
        places = self.places.get(key)
        return self._read(places[0]) if places else None

    def _read(self, at: int) -> dict[str, Any]:
        with self.path.open("rb") as fh:
            fh.seek(at)
            return json.loads(fh.readline())["reply"]

    def save(self, rows: list[dict[str, Any]]) -> None:
        with self._lock, self.path.open("ab") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
            fh.flush()
            os.fsync(fh.fileno())


_journals: dict[Path, Journal] = {}


def journal() -> Journal | None:
    folder = _run_dir()
    if folder is None:
        return None
    if folder not in _journals:
        _journals[folder] = Journal(folder / JOURNAL)
    return _journals[folder]


def forget_unusable_replies(run_dir: Path) -> int:
    """Before a FAILED stage is tried again: drop replies that were cut off or are
    broken JSON, which would otherwise fail it the same way. Returns how many."""
    path = run_dir / JOURNAL
    if not path.exists():
        return 0
    dropped, tmp = 0, path.with_suffix(".tmp")
    with path.open(encoding="utf-8") as old, tmp.open("w", encoding="utf-8", newline="\n") as new:
        for line in old:
            if not line.endswith("\n"):  # cut off by a kill
                break
            row = json.loads(line)
            if "text" in row["reply"] and _unusable(row["reply"]):
                dropped += 1
                continue
            new.write(line)
    os.replace(tmp, path)
    return dropped


def _unusable(reply: dict[str, Any]) -> bool:
    body = (reply["text"] or "").strip()
    if not body or reply.get("finish_reason") in ("length", "max_tokens"):
        return True
    if body.startswith("```"):
        body = body.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    if body[:1] not in "{[":
        return False
    try:
        json.loads(body)
        return False
    except ValueError:
        return True


# --- problems that stop a program -------------------------------------------

def stop_reason(exc: BaseException) -> tuple[str, str] | None:
    """(kind, what to do) when no further call can succeed, else None."""
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    words = str(exc).lower()
    if status == 402 or "insufficient_quota" in words or "credit balance is too low" in words:
        return "credit", "The provider account has no credit left. Add credit, then resume."
    if status in (401, 403):
        return "key", "The provider refused the API key. Correct it in .env, then resume."
    if status == 404:
        return "model", "The provider does not offer this model. Check the preset, then resume."
    return None


def is_outage(exc: BaseException) -> bool:
    """The provider cannot be reached or is failing. A slow reply is not one:
    sending it again would pay again."""
    import anthropic
    import groq
    import openai

    if isinstance(exc, openai.APITimeoutError | anthropic.APITimeoutError | groq.APITimeoutError):
        return False
    if isinstance(exc, openai.APIConnectionError | anthropic.APIConnectionError | groq.APIConnectionError
                  | httpx.ConnectError | httpx.ConnectTimeout):
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and status >= 500


class _State:
    waiting = 0  # requests sent, reply not yet saved
    parked = 0  # of these, not sent yet: waiting for room in the budget
    limit: int | None = None  # most requests at a time; None: no extra limit
    asked = 0  # the most at a time before a rate limit lowered it
    lowered_at = 0.0
    last_success = 0.0
    stopping = False


def stop_program(kind: str, message: str, detail: str = "") -> None:
    """Record why, and end. Called when nothing more should be sent or saved."""
    folder = _run_dir()
    assert folder is not None
    atomic_write_json(folder / PROBLEM, {"kind": kind, "message": message, "detail": detail[:2000]})
    print(f"\n[stopped] {message}", file=sys.stderr, flush=True)
    sys.stdout.flush()
    os._exit(EXIT_STOPPED)


async def stop_after_open_requests(kind: str, message: str, detail: str) -> None:
    if not _State.stopping:
        _State.stopping = True
        end = time.monotonic() + _DRAIN_SECONDS
        while _State.waiting > _State.parked and time.monotonic() < end:
            await asyncio.sleep(0.2)
        stop_program(kind, message, detail)
    await asyncio.Event().wait()  # another call is already stopping the program


async def paid_call(
    request: dict[str, Any],
    send: Callable[[], Awaitable[Any]],
    *,
    pack: Callable[[Any], dict[str, Any]],
    unpack: Callable[[dict[str, Any]], Any],
) -> Any:
    """Send one request, unless this run already has its reply. `send` does its
    own short retries; this adds what only a supervised program does."""
    book = journal()
    if book is None:
        return await send()
    key = request_hash(request)
    if (saved := book.saved(key)) is not None:
        return unpack(saved)
    reply = await _send(send)
    try:
        row = {"hash": key, "task": request.get("task"), "stage": os.environ.get("YEGI_STAGE"),
               "at": time.time(), "reply": pack(reply)}
        await asyncio.to_thread(book.save, [row])
    finally:
        _State.waiting -= 1
    return reply


async def embed_texts(
    request: dict[str, Any], texts: list[str], send: Callable[[list[str]], Awaitable[Any]],
) -> tuple[list[list[float]], int]:
    """Vectors for `texts`, asking only for those this run does not have yet:
    after a kill, the remaining texts fall into other batches. `send` returns an
    object with `vectors` and `prompt_tokens`. Returns (vectors, tokens paid)."""
    book = journal()
    if book is None:
        res = await send(texts)
        return res.vectors, res.prompt_tokens
    keys = [request_hash({**request, "text": t}) for t in texts]
    # A vector depends on nothing but its text, so the first saved one will do.
    have = {k: _floats(r["vector"]) for k in dict.fromkeys(keys) if (r := book.first(k)) is not None}
    missing = list({k: t for k, t in zip(keys, texts, strict=True) if k not in have}.items())
    tokens = 0
    if missing:
        res = await _send(lambda: send([t for _, t in missing]))
        tokens = res.prompt_tokens
        try:
            rows = [{"hash": k, "task": "embeddings", "stage": os.environ.get("YEGI_STAGE"), "at": time.time(),
                     "reply": {"vector": base64.b64encode(array("f", v).tobytes()).decode()}}
                    for (k, _), v in zip(missing, res.vectors, strict=True)]
            await asyncio.to_thread(book.save, rows)
        finally:
            _State.waiting -= 1
        have.update({r["hash"]: _floats(r["reply"]["vector"]) for r in rows})
    return [have[k] for k in keys], tokens


def _floats(packed: str) -> list[float]:
    return list(array("f", base64.b64decode(packed)))


async def _send(send: Callable[[], Awaitable[Any]]) -> Any:
    """Returns with `_State.waiting` still counting this reply; the caller lowers
    it once the reply is saved."""
    outage_minutes = int(os.environ.get("YEGI_OUTAGE_CHECKS", 15))
    pause = float(os.environ.get("YEGI_OUTAGE_WAIT_SECONDS", 60))
    checks = 0
    while True:
        while _State.stopping or (_State.limit is not None and _State.waiting >= _State.limit):
            await asyncio.sleep(0.2)
        _State.waiting += 1
        if _State.limit is None:
            _State.asked = max(_State.asked, _State.waiting)
        started = time.monotonic()
        try:
            reply = await send()
        except BaseException as exc:
            _State.waiting -= 1
            limited = getattr(exc, "status_code", None) == 429
            # Others are getting through: this request is the problem, not the provider.
            alone = _State.last_success > started and not limited
            if not alone and (reason := stop_reason(exc)) is not None:
                await stop_after_open_requests(*reason, detail=str(exc))
            if alone or not (limited or is_outage(exc)):
                raise
            checks += 1
            if checks > outage_minutes:
                await stop_after_open_requests(
                    "outage", "The provider did not answer for a while. Finished work is saved; resume later.",
                    detail=str(exc))
            if limited:
                _State.limit = max(1, min(_State.limit or 10_000, _State.waiting + 1) // 2)
                _State.lowered_at = time.monotonic()
                print(f"[rate limit] continuing with at most {_State.limit} request(s) at a time", flush=True)
            else:
                print(f"[outage] provider unreachable; check {checks} of {outage_minutes}", flush=True)
            await asyncio.sleep(pause)
            continue
        _State.last_success = time.monotonic()
        _recover()
        return reply


RECOVER_EVERY = 30.0  # seconds between steps back up after a rate limit


def _recover() -> None:
    """One more request at a time per RECOVER_EVERY of replies, back to what the stage sent."""
    now = time.monotonic()
    if _State.limit is None or now - _State.lowered_at < RECOVER_EVERY:
        return
    _State.limit += 1
    _State.lowered_at = now
    if _State.limit >= max(1, _State.asked):
        _State.limit = None
        print("[rate limit] back to the stage's own number of requests at a time", flush=True)


# --- the program that started this one --------------------------------------

def end_with_parent() -> None:
    """The supervisor holds the other end of our standard input. When it is gone,
    however it ended, so are we: two programs must never work on one run. One
    byte asks us to stop after the replies being written."""
    if os.environ.get("YEGI_SUPERVISED") != "1":
        return

    def watch() -> None:
        if os.read(0, 1):  # not sys.stdin: its lock would hang the interpreter's exit
            _State.stopping = True
            threading.Thread(target=finish, daemon=True).start()
            os.read(0, 1)
        os._exit(EXIT_STOPPED)

    def finish() -> None:
        end = time.monotonic() + _DRAIN_SECONDS
        while _State.waiting > _State.parked and time.monotonic() < end:
            time.sleep(0.2)
        os._exit(EXIT_STOPPED)

    threading.Thread(target=watch, daemon=True).start()
