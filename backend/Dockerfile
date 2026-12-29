# syntax=docker/dockerfile:1
# =============================================================================
# YEGI backend images, from one file:
#   chat       FastAPI + REST + MCP. The LAST stage, so a plain `docker build`
#              and Render (render.yaml, dockerfilePath) build it.
#   ingestion  the ingestion engine, CLI, scripts and core ontologies
#              (`docker build --target ingestion`, or docker-compose.yml).
# Both run as a non-root user, pin their base images and tools, and carry
# LICENSE, NOTICE and THIRD_PARTY_NOTICES. Only files named below are copied
# (see .dockerignore).
# =============================================================================
ARG PYTHON_IMAGE=python:3.12.16-slim-bookworm

FROM ghcr.io/astral-sh/uv:0.11.5 AS uv

FROM ${PYTHON_IMAGE} AS python
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
RUN groupadd --system --gid 10001 yegi \
 && useradd --system --uid 10001 --gid yegi --create-home --home-dir /home/yegi --shell /usr/sbin/nologin yegi
WORKDIR /app

# --- Python packages: built here, copied into the final images -------------
# Owlready2 bundles the Pellet (AGPL) and HermiT reasoners, which YEGI never
# calls. Their files are deleted in the SAME step that installs them, so no
# layer of a published image contains them. The folders stay, empty: Owlready2
# lists the Pellet folder when it is imported.
FROM python AS chat-packages
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project \
 && rm -rf /opt/venv/lib/python3.*/site-packages/owlready2/pellet \
           /opt/venv/lib/python3.*/site-packages/owlready2/hermit \
 && mkdir /opt/venv/lib/python3.12/site-packages/owlready2/pellet /opt/venv/lib/python3.12/site-packages/owlready2/hermit

FROM python AS ingestion-packages
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md ./
# The modal extra (Apache-2.0, its dependencies MIT/BSD/Apache/PSF): GPU rentals
# on Modal and the DeepInfra watchdog (scripts/modal_watchdog.py) run from here.
RUN uv sync --frozen --no-dev --no-install-project --extra structured --extra modal \
 && rm -rf /opt/venv/lib/python3.*/site-packages/owlready2/pellet \
           /opt/venv/lib/python3.*/site-packages/owlready2/hermit \
 && mkdir /opt/venv/lib/python3.12/site-packages/owlready2/pellet /opt/venv/lib/python3.12/site-packages/owlready2/hermit

# --- Files both images run ---------------------------------------------------
FROM python AS app
ARG YEGI_COMMIT=""
ENV PATH=/opt/venv/bin:${PATH} \
    YEGI_COMMIT=${YEGI_COMMIT} \
    GRAPHRAG_CACHE_ROOT=/data/cache
COPY LICENSE NOTICE pyproject.toml alembic.ini ./
COPY config/*.example.yaml ./config/
COPY backend ./backend
RUN mkdir -p /data/cache && chown -R yegi:yegi /data
LABEL org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.source="https://github.com/vvr-rao/your-end-to-end-graphrag-implementation"

# --- THIRD_PARTY_NOTICES, from what each image contains ---------------------
# Lists every Python and Debian package with version, license and source, the
# option used for multi-licensed ones (docker/licenses/choices.json) and the
# full LGPL and MPL texts. Fails the build on a GPL-only or AGPL package outside
# the base system, an unrecorded choice, a reasoner file, or an LGPL/MPL
# package that was modified or copied into YEGI's code.
FROM app AS chat-notices
COPY --from=chat-packages /opt/venv /opt/venv
COPY docker/licenses /licenses
RUN python /licenses/third_party_notices.py --image chat --out /THIRD_PARTY_NOTICES \
      --site-packages /opt/venv/lib/python3.12/site-packages --dpkg /var/lib/dpkg/status --yegi-code /app

# The Postgres 17 client tools (pg_dump, pg_restore, psql), from the PostgreSQL
# project's Debian repository: `ingest publish-to-server` dumps the local graph and
# loads it into a server, and backs the server up first. Debian's own client (15)
# cannot dump a Postgres 17 database.
FROM app AS ingestion-base
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && install -d /usr/share/postgresql-common/pgdg \
 && curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc https://www.postgresql.org/media/keys/ACCC4CF8.asc \
 && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
      > /etc/apt/sources.list.d/pgdg.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends postgresql-client-17 \
 && apt-get purge -y curl && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*

FROM ingestion-base AS ingestion-notices
COPY --from=ingestion-packages /opt/venv /opt/venv
COPY scripts ./scripts
COPY prebuilt_ontologies ./prebuilt_ontologies
COPY docker/licenses /licenses
RUN python /licenses/third_party_notices.py --image ingestion --out /THIRD_PARTY_NOTICES \
      --site-packages /opt/venv/lib/python3.12/site-packages --dpkg /var/lib/dpkg/status --yegi-code /app \
      --prebuilt /app/prebuilt_ontologies

# --- INGESTION ----------------------------------------------------------------
FROM ingestion-base AS ingestion
COPY --from=ingestion-packages /opt/venv /opt/venv
COPY --from=ingestion-notices /THIRD_PARTY_NOTICES ./
COPY scripts ./scripts
# The core ontologies only, by name: never the whole source_ontologies folder,
# which can hold local copies of ontologies that may not be redistributed.
COPY source_ontologies/core_ontologies/viao_intelligence_artifact_ontology_v2.owl \
     source_ontologies/core_ontologies/foaf.rdf \
     source_ontologies/core_ontologies/org.ttl \
     source_ontologies/core_ontologies/geography_ontology.owl \
     source_ontologies/core_ontologies/geography_features_extension.owl \
     source_ontologies/core_ontologies/time.ttl \
     source_ontologies/core_ontologies/skos.rdf \
     source_ontologies/core_ontologies/domain_concepts.owl \
     source_ontologies/core_ontologies/viao_usage_guide_v2.txt \
     ./source_ontologies/core_ontologies/
# The prebuilt ontologies: their manifests, statement sets, licences and pinned
# sources (FIBO's production release, the OMG Commons library). The base is built
# from them on first use, into the cache volume.
COPY prebuilt_ontologies ./prebuilt_ontologies
COPY source_ontologies/finance_ontologies/prod.rdf.zip ./source_ontologies/finance_ontologies/
# `docker compose exec ingestion ingest ...` (exec does not use the entrypoint; with
# `docker compose run --rm ingestion ingest ...` the entrypoint reads the same words).
RUN printf '#!/bin/sh\nexec python -m backend.app.cli ingest "$@"\n' > /usr/local/bin/ingest \
 && chmod 755 /usr/local/bin/ingest
# Writable by the app's user: a new volume mounted on one starts with its owner.
RUN mkdir -p /app/output_ontologies /app/.runs /app/.build /data/documents /data/staging \
 && chown -R yegi:yegi /app/output_ontologies /app/.runs /app/.build /data
USER yegi
ENV PORT=8100
EXPOSE 8100
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8100'), timeout=4)"]
ENTRYPOINT ["python", "-m", "backend.app.ingestion.container"]

# --- CHAT (last: the default target) -------------------------------------------
FROM app AS chat
COPY --from=chat-packages /opt/venv /opt/venv
COPY --from=chat-notices /THIRD_PARTY_NOTICES ./
USER yegi
# Render sets PORT; docker-compose.yml uses 8000.
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'), timeout=4)"]
CMD ["sh", "-c", "exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT}"]
