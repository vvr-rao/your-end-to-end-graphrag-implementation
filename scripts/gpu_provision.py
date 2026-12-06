#!/usr/bin/env python3
"""Start / stop the DeepInfra mode's dedicated GPU, wherever it can run.

    uv run --with "modal>=1.0" python scripts/gpu_provision.py up --from-sizing .build/sizing.json \
        [--apply-concurrency] [--yes] [--backend deepinfra|modal] [--modal-gpu H200 --modal-num-gpus 2]
    uv run --with "modal>=1.0" python scripts/gpu_provision.py status
    uv run --with "modal>=1.0" python scripts/gpu_provision.py down

`up` first asks DeepInfra for a dedicated deployment (deepinfra_deploy.py
create: the sizing file's chain). The create attempt IS the availability
test -- DeepInfra has no dry-run. If DeepInfra refuses (exit 4: new
deployments disabled, HTTP 503) or no GPU in the chain has capacity (exit 3),
the same model is hosted on Modal (modal_gpu.py up; default 2x H200). Any
other failure stops: it is not an availability problem.

Only the ingestion tasks on the dedicated model move to Modal; retrieval,
judges, embeddings and vision stay on DeepInfra serverless.

On success .env gets DEDICATED_BACKEND (deepinfra|modal) and, for DeepInfra,
DEEPINFRA_FLASH_MODEL; config/models.yaml is re-rendered. Both backends
bill until `down`, which stops whichever is active (sizing file `active`).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SIZING = ROOT / ".build" / "sizing.json"
FALLBACK_EXITS = (3, 4)  # deepinfra_deploy: no capacity / deployments disabled


def _arg(argv: list[str], name: str, default=None):
    if name in argv and argv.index(name) + 1 < len(argv):
        return argv[argv.index(name) + 1]
    return default


def decide(deepinfra_exit: int) -> str:
    """'deepinfra' (it runs), 'modal' (DeepInfra refused) or 'stop'. Pure."""
    if deepinfra_exit == 0:
        return "deepinfra"
    return "modal" if deepinfra_exit in FALLBACK_EXITS else "stop"


def deepinfra_model_id(sizing: dict) -> str | None:
    """'deploy_id:<id>' of the active DeepInfra deployment: the router accepts
    it without knowing the account's username."""
    a = sizing.get("active") or {}
    if a.get("backend", "deepinfra") == "deepinfra" and a.get("deploy_id"):
        return f"deploy_id:{a['deploy_id']}"
    return None


def _run(script: str, args: list[str]) -> int:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args]).returncode


def up(argv: list[str]) -> int:
    from _skillutil import set_env_values

    sizing_path = Path(_arg(argv, "--from-sizing", str(DEFAULT_SIZING)))
    passthru = [a for a in ("--apply-concurrency", "--yes") if a in argv]
    backend = _arg(argv, "--backend")
    rc = 4 if backend == "modal" else None
    if rc is None:
        print("== trying DeepInfra dedicated deployment ==")
        rc = _run("deepinfra_deploy.py", ["create", "--from-sizing", str(sizing_path), *passthru])
    choice = decide(rc) if backend != "deepinfra" else ("deepinfra" if rc == 0 else "stop")
    if choice == "deepinfra":
        sizing = json.loads(sizing_path.read_text())
        mid = deepinfra_model_id(sizing)
        set_env_values({"DEDICATED_BACKEND": "deepinfra", **({"DEEPINFRA_FLASH_MODEL": mid} if mid else {})})
        _run("select_llm_mode.py", ["deepinfra"])
        print("Dedicated GPU: DeepInfra. Stop with: gpu_provision.py down")
        return 0
    if choice == "stop":
        print(f"DeepInfra create failed (exit {rc}) for a reason other than availability; not falling back.")
        return rc or 1
    print("\n== DeepInfra refused; hosting the model on Modal ==")
    margs = ["up", "--from-sizing", str(sizing_path), *passthru,
             "--gpu", _arg(argv, "--modal-gpu", "H200"), "--num-gpus", _arg(argv, "--modal-num-gpus", "2")]
    if _arg(argv, "--wait-min"):
        margs += ["--wait-min", _arg(argv, "--wait-min")]
    return _run("modal_gpu.py", margs)


def down(argv: list[str]) -> int:
    from _skillutil import env_value_nonsecret

    sizing_path = Path(_arg(argv, "--from-sizing", str(DEFAULT_SIZING)))
    sizing = json.loads(sizing_path.read_text()) if sizing_path.exists() else {}
    active = sizing.get("active") or {}
    backend = active.get("backend") or env_value_nonsecret("DEDICATED_BACKEND") or "deepinfra"
    if backend == "modal":
        rc = _run("modal_gpu.py", ["down"])
    elif active.get("deploy_id"):
        rc = _run("deepinfra_deploy.py", ["delete", str(active["deploy_id"])])
    else:
        print("nothing active in the sizing file")
        return 0
    if rc == 0 and sizing:
        sizing["active"] = {**active, "state": "stopped"}
        sizing_path.write_text(json.dumps(sizing, indent=2))
    return rc


def status(argv: list[str]) -> int:
    from _skillutil import env_value_nonsecret

    print(f"DEDICATED_BACKEND={env_value_nonsecret('DEDICATED_BACKEND') or '(unset: deepinfra)'}")
    return _run("modal_gpu.py" if env_value_nonsecret("DEDICATED_BACKEND") == "modal"
                else "deepinfra_deploy.py", ["status"])


def main(argv: list[str]) -> int:
    cmds = {"up": up, "down": down, "status": status}
    if not argv or argv[0] not in cmds:
        print(__doc__)
        return 2
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
