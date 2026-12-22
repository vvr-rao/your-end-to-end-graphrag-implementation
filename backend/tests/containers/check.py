"""Host-side helpers for the container check in CI (.github/workflows/containers.yml).
No paid calls: the containers talk to the fake OpenAI server started here.

    python -m backend.tests.containers.check serve --port 18080 --models DIR/models.yaml --status DIR/fake.json
    python -m backend.tests.containers.check ask --url http://127.0.0.1:8000 --token T
    python -m backend.tests.containers.check memory CONTAINER [--label startup]
    python -m backend.tests.containers.check wait postgres chat ui ingestion   (COMPOSE: the compose command)
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

QUESTION = "Which organization sponsors the Lumen-1 trial?"


def serve(a: argparse.Namespace) -> None:
    from backend.tests.baseline.fake_openai import FakeOpenAI, models_for_fake

    models_for_fake(a.models)
    fake = FakeOpenAI("replies.json", "replies_ingest.json", host=a.host, port=a.port)
    print(f"fake OpenAI on {a.host}:{fake.server.server_port}", flush=True)
    while True:  # until the job ends; the status file says what was asked and what had no reply
        a.status.write_text(json.dumps({"requests": len(fake.requests), "unexpected": fake.unexpected}),
                            encoding="utf-8")
        time.sleep(1)


def ask(a: argparse.Namespace) -> None:
    body = json.dumps({"question": a.question, "mode": "simple_qa", "use_structured_data": False}).encode()
    req = urllib.request.Request(f"{a.url}/qa", data=body, method="POST", headers={
        "Authorization": f"Bearer {a.token}", "Content-Type": "application/json"})
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        reply = json.loads(r.read())
    answer = reply.get("answer") or ""
    cited = reply.get("citations") or reply.get("evidence") or []
    print(json.dumps({"seconds": round(time.monotonic() - started, 1), "answer": answer[:300],
                      "citations": len(cited), "invalid_citations": reply.get("invalid_citations")}))
    if not answer.strip() or not cited:
        sys.exit("no answer, or an answer without sources")
    if a.expect and a.expect not in answer:
        sys.exit(f"the answer does not name {a.expect!r}")


def memory(a: argparse.Namespace) -> None:
    """The container's memory as Docker, the kernel and the process see it."""
    def read(path: str) -> str:
        out = subprocess.run(["docker", "exec", a.container, "cat", path], capture_output=True, text=True)
        return out.stdout if out.returncode == 0 else ""

    stat = dict(line.split() for line in read("/sys/fs/cgroup/memory.stat").splitlines() if line.count(" ") == 1)
    current = int(read("/sys/fs/cgroup/memory.current") or 0)
    peak = int(read("/sys/fs/cgroup/memory.peak") or 0)
    limit = read("/sys/fs/cgroup/memory.max").strip()
    reclaimable = max(0, int(stat.get("file", 0)) - sum(int(stat.get(k, 0)) for k in (
        "shmem", "file_dirty", "file_writeback")))
    status = dict(line.split(":", 1) for line in read("/proc/1/status").splitlines() if ":" in line)

    def mb(n: int) -> float:
        return round(n / 2**20, 1)

    def kb(key: str) -> float:
        return round(int(status.get(key, "0 kB").split()[0]) / 1024, 1)

    docker = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", a.container],
                            capture_output=True, text=True).stdout.strip()
    print(json.dumps({"label": a.label, "container": a.container, "limit": limit,
                      "cgroup_current_mb": mb(current), "in_use_mb": mb(current - reclaimable),
                      "anon_mb": mb(int(stat.get("anon", 0))), "cgroup_peak_mb": mb(peak),
                      "process_rss_mb": kb("VmRSS"), "process_peak_rss_mb": kb("VmHWM"), "docker_stats": docker}))


def wait(a: argparse.Namespace) -> None:
    """Until every named service's container is healthy. (`docker compose up
    --wait` also waits for one-shot services such as `migrate`, and some
    Compose versions count their exit as a failure.)"""
    compose = shlex.split(os.environ.get("COMPOSE", "docker compose"))
    deadline = time.monotonic() + a.timeout
    state: dict[str, str] = {}
    while time.monotonic() < deadline:
        for service in a.services:
            ids = subprocess.run([*compose, "ps", "-q", service], capture_output=True, text=True).stdout.split()
            state[service] = subprocess.run(
                ["docker", "inspect", "-f", "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}",
                 ids[0]], capture_output=True, text=True).stdout.strip() if ids else "not started"
        if all(v == "healthy" for v in state.values()):
            print("healthy: " + ", ".join(a.services))
            return
        if any(v in ("unhealthy", "exited", "dead") for v in state.values()):
            break
        time.sleep(3)
    sys.exit(f"not healthy: {state}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=18080)
    s.add_argument("--models", type=Path, required=True)
    s.add_argument("--status", type=Path, required=True)
    s.set_defaults(func=serve)
    q = sub.add_parser("ask")
    q.add_argument("--url", default="http://127.0.0.1:8000")
    q.add_argument("--token", required=True)
    q.add_argument("--question", default=QUESTION)
    q.add_argument("--expect", default="")
    q.set_defaults(func=ask)
    m = sub.add_parser("memory")
    m.add_argument("container")
    m.add_argument("--label", default="")
    m.set_defaults(func=memory)
    w = sub.add_parser("wait")
    w.add_argument("services", nargs="+")
    w.add_argument("--timeout", type=int, default=300)
    w.set_defaults(func=wait)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
