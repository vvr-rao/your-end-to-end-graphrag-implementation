#!/usr/bin/env bash
# The UI's live test (frontend/e2e/live.spec.ts): CHAT and INGESTION started with
# FAKE provider keys and without .env, on throwaway databases whose names end in
# _test, then Playwright. Used by CI (job ui); runs the same on a developer machine.
#   E2E_DSN   a Postgres server URL whose database name ends in _test (it is
#             migrated; *_chat_test and *_control_test are made beside it)
set -euo pipefail
: "${E2E_DSN:?set E2E_DSN to postgresql://user:pass@host:port/<name>_test}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${E2E_OUT:-$ROOT/frontend/e2e-live}"  # not under test-results: Playwright empties that
mkdir -p "$OUT/documents/e2e"
printf 'A short report about trial follow-up visits in 2025.\n' > "$OUT/documents/e2e/report.txt"

base="${E2E_DSN%/*}"; name="${E2E_DSN##*/}"; stem="${name%_test}"
export YEGI_ENV_FILE=""                       # never read .env
# The shipped settings, not this computer's own config.yaml / models.yaml.
export APP_CONFIG_PATH="$ROOT/config/config.example.yaml"
export MODELS_CONFIG_PATH="$ROOT/config/models.openai.example.yaml"
export DATABASE_URL="$E2E_DSN"
export CONVERSATIONS_DATABASE_URL="$base/${stem}_chat_test"
export CONTROL_DATABASE_URL="$base/${stem}_control_test"
export BEARER_TOKEN="e2e-$(date +%s)-token-long-enough-for-the-check"
export OPENAI_API_KEY="sk-e2e-FAKE-openai-0123456789abcdef"
export ANTHROPIC_API_KEY="sk-ant-e2e-FAKE-anthropic-0123456789"
export GROQ_API_KEY="gsk_e2e_FAKE_groq_0123456789"
export DEEPINFRA_API_KEY="e2e-FAKE-deepinfra-0123456789"
export MODAL_TOKEN_ID="ak-e2e-FAKE-modal-id"
export MODAL_TOKEN_SECRET="as-e2e-FAKE-modal-secret"
export LANGSMITH_API_KEY="lsv2_e2e_FAKE_langsmith"
export HF_TOKEN="hf_e2e_FAKE_token_0123456789"
export YEGI_DOCUMENTS_DIR="$OUT/documents"
export YEGI_UI_ORIGINS="http://localhost:4173"
export FRONTEND_ORIGIN="http://localhost:4173"
cd "$ROOT"
# A fake OpenAI on this computer (backend/tests/baseline/fake_openai.py): the key
# check lists its models and the plan's rate-limit probe asks it, so the fake key
# never leaves this computer.
uv run python -c "
import sys, time
from backend.tests.baseline.fake_openai import FakeOpenAI
fake = FakeOpenAI('replies.json', 'replies_ingest.json')
print(fake.url, flush=True)
time.sleep(24 * 3600)
" > "$OUT/fake_openai.url" 2> "$OUT/fake_openai.log" &
FAKE=$!
for _ in $(seq 60); do [ -s "$OUT/fake_openai.url" ] && break; sleep 1; done
[ -s "$OUT/fake_openai.url" ] || { echo "the fake OpenAI did not start"; cat "$OUT/fake_openai.log"; exit 1; }
export OPENAI_BASE_URL="$(head -1 "$OUT/fake_openai.url")"
uv run python -m backend.app.cli db-migrate
uv run python -m backend.app.cli conversation setup
uv run uvicorn backend.app.main:app --port 8000 > "$OUT/chat.log" 2>&1 &
CHAT=$!
uv run uvicorn backend.app.ingestion.service:app --port 8100 > "$OUT/ingestion.log" 2>&1 &
INGEST=$!
trap 'kill $CHAT $INGEST $FAKE 2>/dev/null || true' EXIT
for url in http://localhost:8000/health http://localhost:8100/health; do
  for _ in $(seq 60); do curl -sf "$url" >/dev/null && break; sleep 1; done
  curl -sf "$url" >/dev/null || { echo "$url does not answer"; tail -40 "$OUT"/*.log; exit 1; }
done
export E2E_LIVE=1 E2E_TOKEN="$BEARER_TOKEN" E2E_LOGS="$OUT/chat.log,$OUT/ingestion.log"
export E2E_FAKE_KEYS="$OPENAI_API_KEY,$ANTHROPIC_API_KEY,$GROQ_API_KEY,$DEEPINFRA_API_KEY,$MODAL_TOKEN_ID,$MODAL_TOKEN_SECRET,$LANGSMITH_API_KEY,$HF_TOKEN"
cd frontend
npx playwright test --project=live "$@"
