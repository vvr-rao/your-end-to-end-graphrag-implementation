#!/usr/bin/env python3
"""The GPU watchdog: a CPU-only Modal function that stops DeepInfra deployments
that a run of `cli ingest` can no longer stop itself (backend/app/gpu/watchdog.py).

    uv run --with "modal>=1.0" python scripts/modal_watchdog.py deploy
    uv run --with "modal>=1.0" python scripts/modal_watchdog.py status

Before `deploy`, store your DeepInfra key as a Modal secret yourself, in the Modal
dashboard (Secrets -> Custom): name `yegi-deepinfra`, key `DEEPINFRA_API_KEY`.
It is never passed through this script. Needs MODAL_TOKEN_ID / MODAL_TOKEN_SECRET
in .env.

It runs every 5 minutes on the smallest CPU container. It only deletes deployments
whose name carries this installation's mark, `yegi-<installation>-`.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "yegi-watchdog"
INTERVAL_MINUTES = 5

image = modal.Image.debian_slim().add_local_file(ROOT / "backend" / "app" / "gpu" / "watchdog.py",
                                                 "/root/yegi_watchdog.py")
app = modal.App(APP_NAME)


def _deepinfra(method: str, path: str) -> object:
    req = urllib.request.Request("https://api.deepinfra.com" + path, method=method,
                                 headers={"Authorization": f"Bearer {os.environ['DEEPINFRA_API_KEY']}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


@app.function(image=image, schedule=modal.Period(minutes=INTERVAL_MINUTES), cpu=0.125, memory=256,
              timeout=600, secrets=[modal.Secret.from_name("yegi-deepinfra")])
def check() -> None:
    sys.path.insert(0, "/root")
    import yegi_watchdog as w

    store = modal.Dict.from_name(w.STORE, create_if_missing=True)
    rows = _deepinfra("GET", "/deploy/list")
    rows = rows if isinstance(rows, list) else rows.get("deployments", [])
    for installation in list(store.keys()):
        mine = store.get(installation) or {"rentals": {}, "log": []}
        stopped = []
        for deploy_id, why in w.to_stop(rows, mine.get("rentals", {}), prefix=f"yegi-{installation}-", now=time.time()):
            try:
                _deepinfra("DELETE", f"/deploy/{deploy_id}")
                stopped.append(deploy_id)
                mine.setdefault("log", []).append({"at": time.time(), "deploy_id": deploy_id, "why": why})
            except Exception as exc:
                mine.setdefault("log", []).append({"at": time.time(), "deploy_id": deploy_id, "error": str(exc)[:200]})
        for _ in range(20):  # confirm they are gone
            left = [r for r in _deepinfra("GET", "/deploy/list") if str(r.get("deploy_id")) in stopped
                    and r.get("status") != "deleted"] if stopped else []
            if not left:
                break
            time.sleep(15)
        mine["log"] = mine.get("log", [])[-50:]
        mine["seen"] = time.time()
        store[installation] = mine


def main(argv: list[str]) -> int:
    sys.path.insert(0, str(ROOT))
    from backend.app.core.config import get_settings

    s = get_settings()
    if not (s.modal_token_id and s.modal_token_secret):
        print("MODAL_TOKEN_ID / MODAL_TOKEN_SECRET are not set in .env (add them yourself).")
        return 2
    env = {**os.environ, "MODAL_TOKEN_ID": s.modal_token_id, "MODAL_TOKEN_SECRET": s.modal_token_secret}
    if argv[:1] == ["deploy"]:
        return __import__("subprocess").run([sys.executable, "-m", "modal", "deploy", __file__], env=env).returncode
    if argv[:1] == ["status"]:
        os.environ.update(env)
        from backend.app.gpu.watchdog import STORE

        for installation, mine in modal.Dict.from_name(STORE, create_if_missing=True).items():
            seen = mine.get("seen")
            print(f"installation {installation}: last check "
                  + (f"{(time.time() - seen) / 60:.0f} min ago" if seen else "never")
                  + f", {len(mine.get('rentals', {}))} rentals recorded")
            for entry in mine.get("log", [])[-10:]:
                print(f"  {time.strftime('%Y-%m-%d %H:%M', time.localtime(entry['at']))} {entry}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
