#!/usr/bin/env python3
"""The GPU watchdog: a CPU-only Modal function that stops DeepInfra deployments
that a run of `cli ingest` can no longer stop itself (backend/app/gpu/watchdog.py).

    uv run --with "modal>=1.0" python scripts/modal_watchdog.py deploy
    uv run --with "modal>=1.0" python scripts/modal_watchdog.py status

The watchdog runs on Modal, not on this computer, and deletes deployments through
DeepInfra's API, so it needs your DeepInfra key at Modal. `deploy` copies it there:
it reads DEEPINFRA_API_KEY from your .env and stores it in your Modal account as the
secret `yegi-deepinfra` (replacing an older copy, so a changed key is picked up by
deploying again). The key goes straight from .env to Modal's API: it is never
printed, logged, written to a file or put on a command line, and errors are shown
with it blanked out. `deploy --keep-secret` leaves the secret as it is (for one you
made yourself in the Modal dashboard). Needs MODAL_TOKEN_ID / MODAL_TOKEN_SECRET and
DEEPINFRA_API_KEY in .env. You may give the watchdog a DeepInfra key of its own, so
you can revoke it without touching your main one: put it in .env as
DEEPINFRA_WATCHDOG_API_KEY, and `deploy` copies that one instead.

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
SECRET = "yegi-deepinfra"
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
              timeout=600, secrets=[modal.Secret.from_name(SECRET)])
def check() -> None:
    sys.path.insert(0, "/root")
    import yegi_watchdog as w

    store = modal.Dict.from_name(w.STORE, create_if_missing=True)
    rows = _deepinfra("GET", "/deploy/list")
    rows = rows if isinstance(rows, list) else rows.get("deployments", [])
    for installation in [k for k in store.keys() if not str(k).startswith("__")]:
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
        store[installation] = mine
    store[w.SEEN] = time.time()  # last: only a check that got this far counts


def copy_key_to_modal(key: str) -> str | None:
    """Store `key` as the Modal secret SECRET. Returns None, or what went wrong with
    the key blanked out. Nothing here prints, logs or returns the key."""
    try:
        modal.Secret.objects.delete(SECRET, allow_missing=True)
        modal.Secret.objects.create(SECRET, {"DEEPINFRA_API_KEY": key})
        return None
    except Exception as exc:  # the message could quote what was sent
        return f"{type(exc).__name__}: {str(exc).replace(key, '[key]')}"


def main(argv: list[str]) -> int:
    sys.path.insert(0, str(ROOT))
    from backend.app.core.config import get_settings

    s = get_settings()
    if not (s.modal_token_id and s.modal_token_secret):
        print("MODAL_TOKEN_ID / MODAL_TOKEN_SECRET are not set in .env (add them yourself).")
        return 2
    env = {**os.environ, "MODAL_TOKEN_ID": s.modal_token_id, "MODAL_TOKEN_SECRET": s.modal_token_secret}
    if argv[:1] == ["deploy"]:
        if "--keep-secret" not in argv:
            key = s.deepinfra_watchdog_api_key or s.deepinfra_api_key
            if not key:
                print("DEEPINFRA_API_KEY is not set in .env (add it yourself). Nothing was deployed.")
                return 2
            os.environ.update(env)
            problem = copy_key_to_modal(key)
            del key
            if problem:
                print(f"Could not store the DeepInfra key at Modal ({problem}). Nothing was deployed.")
                return 1
            print(f"Copied the DeepInfra key from .env to the Modal secret `{SECRET}` (not shown).")
        return __import__("subprocess").run([sys.executable, "-m", "modal", "deploy", __file__], env=env).returncode
    if argv[:1] == ["status"]:
        os.environ.update(env)
        from backend.app.gpu.watchdog import SEEN, STORE

        store = modal.Dict.from_name(STORE, create_if_missing=True)
        seen = store.get(SEEN)
        print("watchdog: last check " + (f"{(time.time() - seen) / 60:.0f} min ago" if seen else "never"))
        for installation, mine in store.items():
            if str(installation).startswith("__"):
                continue
            print(f"installation {installation}: {len(mine.get('rentals', {}))} rentals recorded")
            for entry in mine.get("log", [])[-10:]:
                print(f"  {time.strftime('%Y-%m-%d %H:%M', time.localtime(entry['at']))} {entry}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
