"""Run messages in the web app name its buttons, not commands, flags or the
container's folders (backend/app/ingestion/ui_words.py). The strings are the
engine's own (engine.py, cli.py, gpu_steps.py, control.py)."""
from __future__ import annotations

import re

import pytest

from backend.app.ingestion.ui_words import for_ui, problem_for_ui, result_for_ui

RUN = "261226135920e7f2"


@pytest.mark.parametrize(("message", "says"), [
    ("Paused as requested. Finished work is saved; continue with `ingest resume`.", "the Resume button"),
    (f"Review it. Then continue with `ingest approve {RUN}`.", "the Approve button"),
    (f"The rented GPU waits 300 s for `ingest approve {RUN}`, then it is released.", "the Approve button"),
    (f"Rent it with `ingest approve {RUN}` (--gpu-hours to change the longest time).", "the Approve button"),
    (f"Its results are in `ingest status {RUN}`.", "the run page"),
    ("End this run with `ingest cancel` and start again.", "the Cancel button"),
    ("the one before is kept as yegi_prev for `ingest rollback`", "the Roll back button"),
    (f"The folder changed: accept it with `ingest resume {RUN} --accept-folder`.", "accept the changed folder"),
    ("Nothing was approved. Check the list, then approve again with --apply-edits.", "Check and apply my changes"),
    ("Open /app/output_ontologies/v20261226T000000Z-merge/merged.owl in Protégé and check the classes. "
     "To use changes you saved there, add --apply-edits; without it they are only listed.", "Download merged.owl"),
    ("Change the files in /app/.runs/ingest/x/table-metadata: then approve.", "on this page"),
    ("Try again with --start-anyway to try regardless.", "\"Start anyway\""),
])
def test_engine_messages_name_buttons(message: str, says: str) -> None:
    shown = for_ui(message)
    assert says in shown, shown
    assert not re.search(r"`ingest |--apply-edits|--gpu-hours|--accept-folder|--start-anyway|/app/", shown), shown


def test_paths_of_the_service_are_not_shown() -> None:
    shown = for_ui("Could not read /data/documents/reports/a.pdf: damaged")
    assert "/data/" not in shown and "a folder of the ingestion service" in shown


def test_plain_messages_and_other_values_are_unchanged() -> None:
    assert for_ui("12 new classes") == "12 new classes"
    assert for_ui(None) is None and for_ui(3) == 3
    problem = {"kind": "review", "stage": "review-expanded-ontology", "message": f"Then `ingest approve {RUN}`."}
    assert problem_for_ui(problem) == {**problem, "message": "Then the Approve button."}
    assert result_for_ui({"folder": "/app/x", "classes": 4}) == {"folder": "(a folder of the ingestion service)", "classes": 4}


def test_the_step_limit_error_lists_the_steps() -> None:
    from backend.app.services import ui_settings
    from backend.tests.unit.test_settings_m7d import CONFIG, MODELS

    with pytest.raises(ValueError) as err:
        ui_settings.validate((ui_settings.INGESTION,), CONFIG, {"ingestion.stage_limits_usd": "extract-entitys=5"}, MODELS)
    text = str(err.value)
    assert "extract-entitys is not a step" in text and "extract-entities" in text and "expand-ontology" in text
    assert "ingest status" not in text
