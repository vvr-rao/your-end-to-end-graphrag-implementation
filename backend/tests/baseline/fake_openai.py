"""A local web server that answers like the OpenAI API, from the hand-written
replies. The stages of `cli ingest` are separate programs, so their calls cannot
be replaced in memory; OPENAI_BASE_URL points them here instead."""
from __future__ import annotations

import base64
import json
import re
import threading
import time
from array import array
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

from backend.tests.baseline.support import DATA, ROOT, word_vector

EMBEDDING = "embeddings"


class FakeOpenAI:
    """`requests`: (task, user text) of every request, or (embeddings, text). `before(task)` runs
    before a request is answered; it may kill the caller, or return a
    (status, body) to send instead of the reply. `open`: not answered yet."""

    def __init__(self, *files: str, host: str = "127.0.0.1", port: int = 0) -> None:
        self.entries = [e for f in files for e in json.loads((DATA / f).read_text(encoding="utf-8"))]
        self.requests: list[tuple[str, str]] = []
        self.open: list[tuple[str, str]] = []
        self.unexpected: list[str] = []
        self.probes: list[str] = []  # models whose rate limits a plan asked for
        # GET /models (services/key_check.py): every task name and shipped model, unless a
        # test sets its own list; `refuse_key` answers 401 as for a wrong key.
        shipped = yaml.safe_load((ROOT / "config" / "models.example.yaml").read_text(encoding="utf-8"))
        self.offered: set[str] = {*shipped["tasks"], *(str(t.get("model")) for t in shipped["tasks"].values()),
                                  str((shipped.get("embeddings") or {}).get("model", "text-embedding-3-small"))}
        self.refuse_key = False
        self.model_lists = 0
        # A rented model's name -> the tasks it answers: the task is found from the request.
        self.rented: dict[str, list[str]] = {}
        self.before: Callable[[str], tuple[int, dict[str, Any]] | None] = lambda task: None
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                asked, status, reply = outer.receive(body)
                with outer._lock:  # before the caller can send its next request
                    for a in asked:
                        outer.open.remove(a)
                data = json.dumps(reply).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    for name, value in RATE_LIMIT_HEADERS.items():  # what a high tier says (rate_gate.py reads them)
                        self.send_header(name, value)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:  # the caller was killed
                    self.close_connection = True

            def do_GET(self) -> None:
                outer.model_lists += 1
                status, reply = ((401, {"error": {"message": "Incorrect API key provided"}}) if outer.refuse_key
                                 else (200, {"object": "list", "data": [{"id": m, "object": "model"}
                                                                        for m in sorted(outer.offered)]}))
                data = json.dumps(reply).encode()
                self.send_response(status if self.path.endswith("/models") else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_: Any) -> None:
                pass

        # host 0.0.0.0: also reachable from containers (the container check in CI)
        self.server = ThreadingHTTPServer((host, port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def interrupt(self, kill: Callable[[], Any]) -> list[tuple[str, str]]:
        """Kill the program that is asking. Returns the requests whose replies it
        did not get; replies sent before are given time to be saved first."""
        with self._lock:
            time.sleep(0.3)
            n, cut_off = len(self.requests), list(self.open)
            kill()
        time.sleep(0.5)  # requests that were already on their way
        return cut_off + self.requests[n:]

    def receive(self, body: dict[str, Any]) -> tuple[list[tuple[str, str]], int, dict[str, Any]]:
        if _is_probe(body):  # the plan's rate-limit probe: not a request of the pipeline
            with self._lock:
                self.probes.append(body["model"])
            if body.get("input") is not None:  # the embedding model's probe
                return [], 200, {"object": "list", "model": body["model"],
                                 "usage": {"prompt_tokens": 1, "total_tokens": 1},
                                 "data": [{"object": "embedding", "index": 0, "embedding": base64.b64encode(
                                     array("f", [0.0, 1.0]).tobytes()).decode()}]}
            return [], 200, _completion(body["model"], "hi")
        texts = body.get("input")
        task = EMBEDDING if texts is not None else body["model"]
        user = "" if texts is not None else next(
            m["content"] for m in body["messages"] if m["role"] == "user")
        if task in self.rented:
            task = next((t for t in self.rented[task] if any(
                e["task"] == t and all(c in user for c in e.get("contains", [])) for e in self.entries)), task)
        asked = [(task, t) for t in texts] if texts is not None else [(task, user)]
        with self._lock:
            self.requests += asked
            self.open += asked
        return asked, *(self.before(task) or self._answer(task, user, body))

    def _answer(self, task: str, user: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        texts = body.get("input")
        if texts is not None:
            return 200, {"object": "list", "model": body["model"], "usage": {"prompt_tokens": 1, "total_tokens": 1},
                         "data": [{"object": "embedding", "index": i, "embedding": base64.b64encode(
                             array("f", word_vector(t, body["dimensions"])).tobytes()).decode()}
                             for i, t in enumerate(texts)]}
        if task == "compact_description":  # one for each class asked about
            asked = json.JSONDecoder().raw_decode(user[user.index("[{"):])[0]
            return 200, _completion(task, {"results": [{"iri": c["iri"], "compact_description": f"About {c['name']}."}
                                                       for c in asked]})
        if task == "concept_kind_judge":
            return 200, _completion(task, {"decisions": [{"id": i, "kind": "named"} for i in range(50)]})
        if task == "table_verify":  # every stored query is right
            ids = [{"id": i, "verdict": "ok"} for i in re.findall(r'^  "id": "([^"]+)"', user, re.M)]
            return 200, _completion(task, {"items": ids} if ids else {"columns": []})
        if task == "table_concept_map":  # only the city needs a class, which is new
            city = {"label": "City", "parent_label": "Site"}
            return 200, _completion(task, {"concepts": [
                {"key": k, "iri": None, "label": None} | (city if k.endswith(":city") else {})
                for k in re.findall(r'"key": "([^"]+)"', user.split("CANDIDATE")[0])]})
        hits = [e for e in self.entries if e["task"] == task and all(c in user for c in e.get("contains", []))]
        if len(hits) != 1:
            self.unexpected.append(f"{task}: {len(hits)} matching replies for ...{user[-1500:]}")
            return 400, {"error": {"message": f"no scripted reply for {task}"}}
        reply = hits[0]["reply"]
        if reply == "@same_as_input":
            reply = user.split("INPUT:\n", 1)[1].split("\n\nReturn", 1)[0]
        return 200, _completion(task, reply)


RATE_LIMIT_HEADERS = {"x-ratelimit-limit-tokens": "10000000", "x-ratelimit-remaining-tokens": "9990000",
                      "x-ratelimit-limit-requests": "10000", "x-ratelimit-remaining-requests": "9990"}


def _is_probe(body: dict[str, Any]) -> bool:
    """backend/app/services/concurrency_sizing.py's probe: "hi", at most 16 tokens back;
    for the embedding model, the single input "hi" (no dimensions asked)."""
    if body.get("input") == "hi" and "dimensions" not in body:
        return True
    messages = body.get("messages") or []
    return (len(messages) == 1 and messages[0].get("content") == "hi"
            and (body.get("max_tokens") == 1 or body.get("max_completion_tokens") == 16))


def _completion(task: str, reply: Any) -> dict[str, Any]:
    return {
        "id": "x", "object": "chat.completion", "created": 0, "model": task,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": reply if isinstance(reply, str) else json.dumps(reply)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def models_for_fake(path: Path) -> None:
    """The shipped task settings, with every chat model named after its task."""
    models = yaml.safe_load((ROOT / "config" / "models.example.yaml").read_text(encoding="utf-8"))
    for task, spec in models["tasks"].items():
        if task != EMBEDDING:
            spec.update(provider="openai", model=task, stream=False)
            for key in ("reasoning_effort", "fallback_provider"):
                spec.pop(key, None)
    models["defaults"]["retries"] = {"max_attempts": 2, "initial_wait_seconds": 0.01, "max_wait_seconds": 0.05}
    models["prices"] = {task: {"input": 0.01, "output": 0.05} for task in models["tasks"] if task != EMBEDDING}
    path.write_text(yaml.safe_dump(models), encoding="utf-8")
