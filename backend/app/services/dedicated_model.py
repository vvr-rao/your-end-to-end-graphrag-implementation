"""Where the DeepInfra mode's DEDICATED model runs, and how the preset is
rendered for it.

The deepinfra preset names the dedicated Qwen3.8-27B deployment with the
placeholder ``__DEEPINFRA_FLASH_MODEL__`` (ingestion/creation tasks only;
retrieval, judges, embeddings and vision are serverless DeepInfra). The GPU
behind it is either

* ``deepinfra`` -- a DeepInfra dedicated deployment (scripts/deepinfra_deploy.py),
  model id "<username>/<name>" from DEEPINFRA_FLASH_MODEL; or
* ``modal`` -- the same checkpoint on Modal (scripts/modal_gpu.py), used when
  DeepInfra refuses to create deployments. Those tasks then get
  ``provider: modal`` and model ``modal/qwen27b``; a task's serverless
  ``fallback_model`` stays on DeepInfra (``fallback_provider: deepinfra``).

DEDICATED_BACKEND in .env (written by scripts/gpu_provision.py) says which.
"""
from __future__ import annotations

import re

PLACEHOLDER = "__DEEPINFRA_FLASH_MODEL__"
MODAL_SERVED_MODEL = "modal/qwen27b"
BACKENDS = ("deepinfra", "modal")

# Every dedicated task in the preset is written as
#   provider: deepinfra
#   model: __DEEPINFRA_FLASH_MODEL__
_PAIR = re.compile(r"provider:\s*deepinfra(\r?\n[ \t]+)model:\s*" + re.escape(PLACEHOLDER))
_FALLBACK = re.compile(r"^([ \t]+)(fallback_model:[^\r\n]*)(\r?\n)", re.MULTILINE)


def render(text: str, *, backend: str, flash: str | None) -> str:
    """The preset with the dedicated model filled in for `backend`.

    deepinfra: placeholder -> `flash` (left in place when unset, so creation
    tasks fail loudly with a 404 instead of hitting some other model).
    modal: those tasks -> provider modal / MODAL_SERVED_MODEL, plus
    `fallback_provider: deepinfra` under every `fallback_model`.
    """
    if backend not in BACKENDS:
        raise ValueError(f"unknown dedicated backend {backend!r} (expected one of {BACKENDS})")
    if backend == "modal":
        text = _PAIR.sub(lambda m: f"provider: modal{m.group(1)}model: {MODAL_SERVED_MODEL}", text)
        if re.search(r"^[ \t]+model:\s*" + re.escape(PLACEHOLDER), text, re.MULTILINE):
            raise ValueError("a dedicated task is not written as 'provider: deepinfra' + "
                             "'model: __DEEPINFRA_FLASH_MODEL__'; cannot move it to Modal")
        return _FALLBACK.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}"
                             f"{m.group(1)}fallback_provider: deepinfra{m.group(3)}", text)
    return text.replace(PLACEHOLDER, flash) if flash else text
