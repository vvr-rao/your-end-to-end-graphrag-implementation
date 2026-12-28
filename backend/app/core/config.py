"""
Runtime configuration loaded once at startup.

- Secrets / connection strings come from `.env` (validated by pydantic-settings).
- Tuning knobs (chunk sizes, model task map, etc.) come from
  `config/config.yaml` and `config/models.yaml`.
- Both layers are merged into a single `Settings` instance accessible via
  `get_settings()`.
"""

from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import yaml
from pydantic import SecretStr, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "config"


def cache_root() -> Path:
    """Root of the on-disk caches (summaries, tables, corpus profiles).

    `GRAPHRAG_CACHE_ROOT` relocates it -- used to give each benchmark arm its
    own cache, so that no arm starts from results another one paid for. (Every
    key names the models used: the table cache hashes its version, the vision
    models and the document bytes.)
    """
    override = os.environ.get("GRAPHRAG_CACHE_ROOT")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "your-end-to-end-graphrag-implementation"


class Settings(BaseSettings):
    """Environment-driven secrets and connection strings."""

    # --- Secrets / connection strings (from .env) ---
    database_url: str = Field(
        ...,
        description=(
            "Postgres DSN. Accepts the bare Supabase format "
            "(postgresql://postgres:PASSWORD@db.xxx.supabase.co:5432/postgres); "
            "the validator below normalizes the scheme to asyncpg and appends "
            "?ssl=require for *.supabase.co hosts."
        ),
    )

    openai_api_key: str | None = None
    groq_api_key: str | None = None
    anthropic_api_key: str | None = None
    deepinfra_api_key: str | None = None
    # Optional: a DeepInfra key for the GPU watchdog only. scripts/modal_watchdog.py
    # deploy copies it (else DEEPINFRA_API_KEY) to a Modal secret; never shown.
    deepinfra_watchdog_api_key: str | None = None
    # Modal fallback for the DeepInfra mode's dedicated GPU (scripts/gpu_provision.py).
    # MODAL_TOKEN_ID / MODAL_TOKEN_SECRET authenticate the Modal client (user
    # sets them). MODAL_LLM_BASE_URL (".../v1") and MODAL_LLM_API_KEY (the
    # vLLM server's own key) are written by scripts/modal_gpu.py up.
    modal_token_id: str | None = None
    modal_token_secret: str | None = None
    modal_llm_base_url: str | None = None
    modal_llm_api_key: str | None = None
    # Evaluations only (eval-dataset, eval-questions --langsmith).
    langsmith_api_key: str | None = None

    render_api_key: str | None = None

    storage_dir: Path = Path("./uploads")
    bearer_token: str = Field(..., description="Single shared API auth token")

    frontend_origin: str = Field(
        "http://localhost:5173",
        description=(
            "CORS allow-origin(s) for the React UI. Comma-separate to allow "
            "multiple (e.g. dev + prod): "
            "'http://localhost:5173,https://your-frontend.onrender.com'."
        ),
    )

    ui_origins: str = Field(
        "",
        description=(
            "The addresses the bundled UI is served from (YEGI_UI_ORIGINS, set by "
            "docker-compose.yml). Always allowed, in addition to FRONTEND_ORIGIN, so a "
            "FRONTEND_ORIGIN copied from .env.example cannot lock the UI out."
        ),
        validation_alias="YEGI_UI_ORIGINS",
    )

    @property
    def frontend_origins(self) -> list[str]:
        """`frontend_origin` (CSV) plus the bundled UI's own addresses."""
        out: list[str] = []
        for o in [*self.frontend_origin.split(","), *self.ui_origins.split(",")]:
            if o.strip() and o.strip().rstrip("/") not in out:
                out.append(o.strip().rstrip("/"))
        return out

    log_level: str = "INFO"
    env: str = "development"

    model_config = SettingsConfigDict(
        # YEGI_ENV_FILE: another file, or empty for none (tests; containers that
        # receive their variables from outside).
        env_file=os.environ.get("YEGI_ENV_FILE", str(REPO_ROOT / ".env")) or None,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Saved conversations. Unset: they stay in the graph database. Required for
    # `cli ingest`, which replaces the graph database as a whole.
    conversations_database_url: str | None = None
    # Runs, approvals and costs of `cli ingest`. Unset: `<graph database>_control`
    # on the same server.
    control_database_url: str | None = None
    # The server's graph database that `ingest publish-to-server` sends a graph
    # to (such as Supabase behind Render). Secret: never shown, logged or saved.
    yegi_server_database_url: SecretStr | None = None

    @field_validator("database_url", "conversations_database_url", "control_database_url", mode="after")
    @classmethod
    def _normalize_database_url(cls, raw: str | None) -> str | None:
        return _normalize_postgres_dsn(raw) if raw else None

    # --- Layered YAML config (loaded lazily) ---
    @property
    def app_config(self) -> dict[str, Any]:
        # APP_CONFIG_PATH / MODELS_CONFIG_PATH point a run at an alternate
        # file (e.g. one benchmark arm) without swapping config/*.yaml.
        cfg = _load_yaml(app_config_path())
        # A blank `concurrency:` value is no value: `cli ingest` sizes it for each run
        # (backend/app/ingestion/concurrency.py); a command run by hand uses its default.
        if isinstance(cfg.get("concurrency"), dict):
            cfg["concurrency"] = {k: v for k, v in cfg["concurrency"].items() if v not in (None, "")}
        return apply_embedding_profile(cfg, self.models_config)

    @property
    def models_config(self) -> dict[str, Any]:
        return _load_yaml(models_config_path())


def app_config_path() -> Path:
    return Path(os.environ.get("APP_CONFIG_PATH") or CONFIG_DIR / "config.yaml")


def models_config_path() -> Path:
    return Path(os.environ.get("MODELS_CONFIG_PATH") or CONFIG_DIR / "models.yaml")


_SUPABASE_HOST_SUFFIXES = (".supabase.co", ".supabase.com")


def _normalize_postgres_dsn(raw: str) -> str:
    """Accept bare `postgresql://` DSNs (e.g. Supabase) and produce an
    asyncpg-driver DSN with SSL forced on for managed hosts.

    Rules:
      1. `postgresql://` (or `postgres://`) → `postgresql+asyncpg://`.
      2. For any Supabase host (.supabase.co direct, OR .supabase.com pooler):
         force `sslmode=require` if no `ssl`/`sslmode` param is present.
         asyncpg's default is `prefer`, which silently falls back to plaintext
         if the server allows it — Supabase's pooler does allow plaintext, so
         omitting this means passwords + queries travel unencrypted.
      3. Already-normalized DSNs pass through unchanged.
    """
    parts = urlsplit(raw)

    scheme = parts.scheme
    if scheme in ("postgresql", "postgres"):
        scheme = "postgresql+asyncpg"

    query_pairs = parse_qsl(parts.query, keep_blank_values=True)
    query_keys = {k.lower() for k, _ in query_pairs}

    hostname = (parts.hostname or "").lower()
    is_supabase = any(hostname.endswith(suffix) for suffix in _SUPABASE_HOST_SUFFIXES)
    if is_supabase and "ssl" not in query_keys and "sslmode" not in query_keys:
        query_pairs.append(("sslmode", "require"))

    return urlunsplit((scheme, parts.netloc, parts.path, urlencode(query_pairs), parts.fragment))


_YAML_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def config_file(path: Path) -> Path:
    """The file itself, or the shipped example when the user has none."""
    # Prefer the user's local .yaml (gitignored, may be tuned). Fall back
    # to the tracked .example.yaml so deployed images (which only ship the
    # examples, never the gitignored real files) boot cleanly. The two
    # files are functionally identical -- they differ only in comments.
    if not path.exists():
        example = path.with_name(f"{path.stem}.example{path.suffix}")
        if example.exists():
            path = example
        else:
            raise FileNotFoundError(
                f"Missing {path.name} and {example.name}. Did you `cp "
                f"config/{path.stem}.example.yaml config/{path.name}`?"
            )
    return path


def _load_yaml(path: Path) -> dict[str, Any]:
    path = config_file(path)
    # Parsed once per file version: every config lookup used to re-read and
    # re-parse the YAML (config.yaml is 1,000+ lines); retrieval reads ~240
    # values per question, which was most of its CPU time. The file's
    # modification time and size are the key, so an edited file is re-read.
    # Callers get their own copy (some modify what they receive).
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    cached = _YAML_CACHE.get(key)
    if cached is None:
        with path.open("r", encoding="utf-8") as f:
            cached = yaml.safe_load(f) or {}
        for old in [k for k in _YAML_CACHE if k[0] == key[0]]:
            del _YAML_CACHE[old]
        _YAML_CACHE[key] = cached
    return copy.deepcopy(cached)


def apply_embedding_profile(app_cfg: dict[str, Any], models_cfg: dict[str, Any]) -> dict[str, Any]:
    """Overlay the active embedding model's calibrated thresholds.

    Similarity thresholds (probe distance floors, the relationship hop floor,
    ...) are measured on ONE embedding model's distance distribution. An
    optional block

        embedding_profiles:
          Qwen/Qwen3-Embedding-8B:
            qa.relationship_similarity: 0.62

    replaces those dotted keys when that model is the configured embedder.
    No block, or no entry for the active model -> config returned unchanged.
    """
    profiles = app_cfg.get("embedding_profiles") or {}
    spec = ((models_cfg or {}).get("tasks") or {}).get("embeddings") or {}
    overrides = profiles.get(spec.get("model", "text-embedding-3-small")) or {}
    if not overrides:
        return app_cfg
    import copy

    out = copy.deepcopy(app_cfg)
    for dotted, value in overrides.items():
        node = out
        *parents, leaf = str(dotted).split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return out


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
