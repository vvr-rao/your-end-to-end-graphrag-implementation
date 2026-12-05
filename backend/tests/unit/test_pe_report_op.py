"""pe_report records which build ran: prune-expand and expand-only share one
tracker step (same place in the build order), told apart by `op`."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _load(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.mark.parametrize("op", ["prune-expand", "expand-only"])
def test_the_recorded_step_says_which_build_ran(tmp_path, monkeypatch, op):
    state = tmp_path / "state.jsonl"
    monkeypatch.setenv("YEGI_STATE_FILE", str(state))
    pe_report = _load("pe_report")
    monkeypatch.setattr(pe_report.build_state, "STATE", state)
    folder = tmp_path / f"v20261205T000000Z-{op}"
    folder.mkdir()
    for s in pe_report.SENTINELS:
        (folder / s).write_text("{}")
    assert pe_report.main(["--dir", str(folder)]) == 0
    rec = json.loads(state.read_text().splitlines()[-1])
    assert rec["step"] == "prune-expand"
    assert rec["details"]["op"] == op
