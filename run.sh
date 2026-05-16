#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────
# AUP Node — local dev runner
# Usage: ./run.sh [port]
# Requires: Python 3.10+, pip
# ──────────────────────────────────────────────────────────────────────────
set -e

PORT=${1:-8000}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/.venv"

# ── 1. Create venv if missing ─────────────────────────────────────────────
if [ ! -d "$VENV" ]; then
  echo "Creating virtual environment..."
  python3 -m venv "$VENV"
fi

# ── 2. Install / sync deps ────────────────────────────────────────────────
echo "Installing dependencies..."
"$VENV/bin/pip" install --quiet -e ".[dev]"
"$VENV/bin/pip" install --quiet socksio  # needed when behind SOCKS proxy

# ── 3. Generate signing key if missing ───────────────────────────────────
mkdir -p "$SCRIPT_DIR/keys" "$SCRIPT_DIR/data"
KEY_FILE="$SCRIPT_DIR/keys/ed25519.pem"
if [ ! -f "$KEY_FILE" ]; then
  echo "Generating Ed25519 signing key at $KEY_FILE ..."
  PYTHONPATH="$SCRIPT_DIR" AUP_SIGNING_KEY_FILE="$KEY_FILE" \
    "$VENV/bin/python" -c "from aup.network.signing import load_or_generate_signer; load_or_generate_signer()"
  echo "Key generated."
fi

# ── 4. Load .env if present ───────────────────────────────────────────────
if [ -f "$SCRIPT_DIR/.env" ]; then
  set -a
  source "$SCRIPT_DIR/.env"
  set +a
fi

# ── 5. Defaults (overridden by .env) ─────────────────────────────────────
export AUP_PRINCIPAL_ID="${AUP_PRINCIPAL_ID:-did:web:localhost%3A$PORT}"
mkdir -p "$SCRIPT_DIR/data"
export AUP_STORAGE_URL="${AUP_STORAGE_URL:-sqlite+aiosqlite:///$SCRIPT_DIR/data/aup.db}"
export AUP_SIGNING_KEY_FILE="${AUP_SIGNING_KEY_FILE:-$KEY_FILE}"
export AUP_LOG_LEVEL="${AUP_LOG_LEVEL:-INFO}"
export LITELLM_MODEL="${LITELLM_MODEL:-anthropic/claude-haiku-4-5-20251001}"
export PYTHONPATH="$SCRIPT_DIR"

echo ""
echo "  AUP Node starting"
echo "  Principal : $AUP_PRINCIPAL_ID"
echo "  Storage   : $AUP_STORAGE_URL"
echo "  Port      : $PORT"
echo "  Model     : $LITELLM_MODEL"
echo ""
echo "  Endpoints:"
echo "    GET  http://localhost:$PORT/health"
echo "    GET  http://localhost:$PORT/.well-known/did.json"
echo "    POST http://localhost:$PORT/principal/claims"
echo "    POST http://localhost:$PORT/principal/bundles"
echo "    POST http://localhost:$PORT/principal/grants"
echo "    GET  http://localhost:$PORT/principal/audit"
echo "    GET  http://localhost:$PORT/docs  (Swagger UI)"
echo ""

exec "$VENV/bin/uvicorn" aup.interface.api:app \
  --host 0.0.0.0 \
  --port "$PORT" \
  --reload
