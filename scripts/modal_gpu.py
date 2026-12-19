#!/usr/bin/env python3
"""Host the DeepInfra mode's dedicated Qwen3.8-27B on Modal (vLLM).

    uv run --with "modal>=1.0" python scripts/modal_gpu.py up [--gpu H200 --num-gpus 2] \
        [--from-sizing .build/sizing.json] [--apply-concurrency] [--wait-min 30] [--yes]
    uv run --with "modal>=1.0" python scripts/modal_gpu.py status
    uv run --with "modal>=1.0" python scripts/modal_gpu.py down

Normally called by scripts/gpu_provision.py when DeepInfra refuses to create
a deployment. Only the ingestion tasks that use the dedicated model move here;
retrieval, judges, embeddings and vision stay on DeepInfra serverless.

PAID: Modal bills per GPU-second from the moment the serving container starts
until `down` (2x H200 ~ $9.98/hour, modal.com/pricing 2026-12). `up` asks for
a typed "yes" unless --yes (passed by the skills only after the user approved
in chat). Every up/down is appended to the GPU ledger (.build/gpu_ledger.jsonl)
with deploy_id "modal:<function call id>", priced like DeepInfra deployments.

`up`: deploy scripts/modal_vllm_app.py, download the weights on a CPU
container (once; kept in a Modal Volume), spawn the GPU server, wait for
GET /v1/models, then write DEDICATED_BACKEND=modal, MODAL_LLM_BASE_URL and
(first time) a generated MODAL_LLM_API_KEY into .env, record `active` in the
sizing file and re-render config/models.yaml. `down` stops the Modal app
(terminates its containers -> billing stops).

Needs MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in .env (the user adds them; values
are passed to the Modal client through the environment, never printed).
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
APP_FILE = ROOT / "scripts" / "modal_vllm_app.py"
APP_NAME = "yegi-qwen27b"
ENDPOINT_DICT = "yegi-qwen27b-endpoint"
DEFAULT_LEDGER = ROOT / ".build" / "gpu_ledger.jsonl"
DEFAULT_SIZING = ROOT / ".build" / "sizing.json"
REPO = "Qwen/Qwen3.8-27B-FP8"
SERVED = "modal/qwen27b"  # the id in models.yaml (_dedicated.MODAL_SERVED_MODEL)
MAX_MODEL_LEN = 262_144

# Modal list prices (modal.com/pricing, per second x 3600; 2026-12-06).
MODAL_USD_HR = {"H100": 4.29, "H200": 4.99, "B200": 7.49}
# The DeepInfra sizing catalog's GPU name for the same card (KV/concurrency
# math in deepinfra_sizing.py is per card, not per host).
SIZING_GPU = {"H100": "H100-80GB", "H200": "H200-141GB", "B200": "B200-180GB"}


def _arg(argv: list[str], name: str, default=None):
    if name in argv and argv.index(name) + 1 < len(argv):
        return argv[argv.index(name) + 1]
    return default


def _modal_env() -> dict[str, str]:
    """Process env for the Modal client with the user's token from .env."""
    from backend.app.core.config import get_settings

    s = get_settings()
    if not (s.modal_token_id and s.modal_token_secret):
        raise SystemExit("MODAL_TOKEN_ID / MODAL_TOKEN_SECRET are not set in .env "
                         "(add them yourself: modal.com -> Settings -> API Tokens; never paste them in chat)")
    return {"MODAL_TOKEN_ID": s.modal_token_id, "MODAL_TOKEN_SECRET": s.modal_token_secret}


def sized_option(sizing: dict | None, gpu: str, num_gpus: int) -> dict | None:
    """The sizing file's single-instance option for `num_gpus` x `gpu`
    (its concurrency + max_batch_size), from the recommendation or its
    fallbacks. Pure (unit-tested)."""
    if not sizing:
        return None
    want = SIZING_GPU.get(gpu, gpu)
    head = {k: sizing[k] for k in ("option", "concurrency", "max_batch_size") if k in sizing}
    for c in [head, *(sizing.get("fallbacks") or [])]:
        o = c.get("option") or {}
        if o.get("gpu") == want and int(o.get("num_gpus", 0)) == num_gpus and int(o.get("instances", 1)) == 1:
            return c
    return None


def models_ready(base_url: str, api_key: str, timeout: float = 15.0) -> bool:
    req = urllib.request.Request(base_url.rstrip("/") + "/models",
                                 headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return False


def reported_weights(base_url: str, api_key: str, served: str, timeout: float = 15.0) -> str | None:
    """The weights the running server says it loaded (vLLM: `root` of the
    model in GET /v1/models), or None."""
    req = urllib.request.Request(base_url.rstrip("/") + "/models",
                                 headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            models = json.loads(r.read().decode("utf-8")).get("data") or []
    except (urllib.error.URLError, TimeoutError, ValueError, OSError, AttributeError):
        return None
    return next((m.get("root") for m in models if m.get("id") == served), None)


def _render_models() -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "select_llm_mode.py"), "deepinfra"],
                   check=False)


def up(argv: list[str]) -> int:
    import deepinfra_deploy as dd
    from _skillutil import set_env_values

    gpu = _arg(argv, "--gpu", "H200")
    n = int(_arg(argv, "--num-gpus", "2"))
    if gpu not in MODAL_USD_HR:
        raise SystemExit(f"--gpu must be one of {sorted(MODAL_USD_HR)}")
    usd_hr = MODAL_USD_HR[gpu] * n
    sizing_path = Path(_arg(argv, "--from-sizing", str(DEFAULT_SIZING)))
    sizing = json.loads(sizing_path.read_text()) if sizing_path.exists() else None
    opt = sized_option(sizing, gpu, n)
    seqs = int(_arg(argv, "--max-num-seqs", 0) or (opt or {}).get("max_batch_size") or 64)
    label = f"Modal {n}x {gpu} (Qwen3.8-27B FP8, vLLM)"
    print(f"Will start: {label}  ${usd_hr:.2f}/hour, max {seqs} concurrent sequences.")
    print("Bills from container start until `down`; weights download first on a CPU container.")
    if "--yes" not in argv and input('Type "yes" to start: ').strip().lower() != "yes":
        print("not started.")
        return 1

    env = {**os.environ, **_modal_env(), "MODAL_VLLM_GPU": f"{gpu}:{n}"}
    os.environ.update(_modal_env())
    from backend.app.core.config import get_settings

    key = get_settings().modal_llm_api_key
    if not key:
        key = secrets.token_urlsafe(32)
        set_env_values({"MODAL_LLM_API_KEY": key})
        print("  generated MODAL_LLM_API_KEY -> .env (the vLLM server's own key)")

    print(f"- deploying {APP_FILE.relative_to(ROOT)} ...")
    subprocess.run([sys.executable, "-m", "modal", "deploy", str(APP_FILE)], env=env, check=True)

    import modal

    print(f"- downloading {REPO} into the Modal volume (CPU; skipped when cached) ...")
    # The path of the downloaded snapshot names the repo and the exact commit. The
    # server loads that path and reports it back, which confirms the weights.
    weights = modal.Function.from_name(APP_NAME, "download").remote(REPO)

    run_id = uuid.uuid4().hex[:12]
    call = modal.Function.from_name(APP_NAME, "serve").spawn(
        run_id=run_id, api_key=key, repo=weights or REPO, served_model=SERVED,
        tensor_parallel=n, max_model_len=MAX_MODEL_LEN, max_num_seqs=seqs,
    )
    did = f"modal:{call.object_id}"
    led = Path(_arg(argv, "--ledger", str(DEFAULT_LEDGER)))
    dd.ledger(led, {"event": "create", "deploy_id": did, "usd_hr": usd_hr, "label": label,
                    "backend": "modal"})
    print(f"- GPU server spawned ({did}); waiting for vLLM to load ...")

    endpoint = modal.Dict.from_name(ENDPOINT_DICT, create_if_missing=True)
    # First start measured 2026-12-06: >20 min from spawn to ready (GPU
    # queue + 10 GB image + weights + compile + CUDA graphs); later starts
    # reuse the committed compile cache.
    deadline = time.monotonic() + float(_arg(argv, "--wait-min", 40)) * 60
    base_url = None
    while time.monotonic() < deadline:
        try:
            call.get(timeout=0)
            print("  the serving function exited before vLLM was ready; stopping")
            break
        except Exception as exc:
            # Still running: get(timeout=0) raises TimeoutError (builtin or
            # modal.exception's subclass, depending on the client version).
            if not (isinstance(exc, TimeoutError) or type(exc).__name__ == "TimeoutError"):
                print(f"  the serving function failed: {type(exc).__name__}: {exc}")
                break
        info = endpoint.get(run_id)
        if info and not info.get("seen"):
            print(f"  container started {time.strftime('%H:%M:%S')} (GPU billing from here); loading vLLM ...")
            endpoint[run_id] = {**info, "seen": True}
        if info and info.get("url"):
            url = info["url"].rstrip("/") + "/v1"
            if models_ready(url, key):
                base_url = url
                break
        time.sleep(20)
    if not base_url:
        down([], quiet=True)
        print("Modal server did not become ready; stopped (nothing left running).")
        return 5

    from backend.app.services.rented_models import record_rental

    confirmed = record_rental(SERVED, rental=did, requested=weights,
                              reported=reported_weights(base_url, key, SERVED))
    print(f"  weights confirmed by the server: {confirmed}; saved results are shared with other rentals of them."
          if confirmed else
          "  the server did not confirm the exact weights; saved results are reused during this rental only.")
    set_env_values({"DEDICATED_BACKEND": "modal", "MODAL_LLM_BASE_URL": base_url})
    if sizing is not None:
        sizing["active"] = {**(opt or {}), "backend": "modal", "deploy_id": did,
                            "model_name": SERVED, "label": label, "usd_hr": usd_hr,
                            "state": "running", "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        sizing_path.write_text(json.dumps(sizing, indent=2))
    print(f"\n{label} is running ({did}), billing ${usd_hr:.2f}/hour.")
    print("MODAL_LLM_BASE_URL and DEDICATED_BACKEND=modal written to .env.")
    if opt and "--apply-concurrency" in argv:
        from tpm_check import apply_concurrency

        path = ROOT / "config" / "config.yaml"
        for line in apply_concurrency(path, opt["concurrency"]) or ["(already at these values)"]:
            print(f"  {line}")
    _render_models()
    print('Stop billing when done: uv run --with "modal>=1.0" python scripts/modal_gpu.py down')
    return 0


def down(argv: list[str], quiet: bool = False) -> int:
    import deepinfra_deploy as dd

    env = {**os.environ, **_modal_env()}
    res = subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"],
                         env=env, capture_output=True, text=True)
    if res.returncode != 0 and not quiet:
        print((res.stderr or res.stdout).strip()[:400])
    led = Path(_arg(argv, "--ledger", str(DEFAULT_LEDGER)))
    open_ids = [r["deploy_id"] for r in dd.gpu_hours(led)
                if r.get("hours") is None and str(r["deploy_id"]).startswith("modal:")]
    for did in open_ids:
        dd.ledger(led, {"event": "delete", "deploy_id": did, "backend": "modal"})
    for row in dd.gpu_hours(led):
        if row["deploy_id"] in open_ids:
            print(f"stopped {row['deploy_id']}: billed ~{row['hours']} h, ~${row['usd']}")
    if not open_ids and not quiet:
        print("no running Modal server in the ledger; app stop sent anyway")
    return 0 if res.returncode == 0 else 1


def status(argv: list[str]) -> int:
    import deepinfra_deploy as dd

    from backend.app.services.deepinfra_dedicated import modal_status

    print(f"Modal server: {modal_status()}")
    led = Path(_arg(argv, "--ledger", str(DEFAULT_LEDGER)))
    for row in dd.gpu_hours(led):
        if str(row["deploy_id"]).startswith("modal:"):
            print(row)
    return 0


def main(argv: list[str]) -> int:
    cmds = {"up": up, "down": down, "status": status}
    if not argv or argv[0] not in cmds:
        print(__doc__)
        return 2
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
