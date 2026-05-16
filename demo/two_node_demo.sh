#!/usr/bin/env bash
# Two-node AUP demo.
#
# Runs Bob's node on :8001 alongside the already-running Alice on :8000,
# then drives an exchange from Alice to Bob:
#   1. Alice creates a claim and bundle.
#   2. Alice issues a grant to Bob.
#   3. Alice initiates an exchange (probe + bundle-offer to Bob).
#   4. Bob's API verifies the signature, audits, and responds with
#      a VALIDATION_RESULT back to Alice.
#   5. Both audit logs show the cross-node activity.
#
# Limitations: only bundle-offer is auto-handled on the receive side;
# probe-request and validation-result are logged/audited but not progressed.

set -euo pipefail

REPO="/Users/gabrielrapaport/Documents/Claude/Projects/Bedrock AUP MVP/aup-implementation"
ALICE="http://127.0.0.1:8000"
BOB="http://127.0.0.1:8001"
BOB_DID="did:web:localhost%3A8001"

cleanup() {
  if [[ -n "${BOB_PID:-}" ]] && kill -0 "$BOB_PID" 2>/dev/null; then
    echo "stopping bob (pid $BOB_PID)"
    kill "$BOB_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# ── 1. Start Bob ────────────────────────────────────────────────────────
mkdir -p "$REPO/data/bob" "$REPO/keys/bob"
echo ">> starting bob on :8001"
cd "$REPO"
AUP_PRINCIPAL_ID="$BOB_DID" \
AUP_STORAGE_URL="sqlite+aiosqlite:///$REPO/data/bob/aup.db" \
AUP_SIGNING_KEY_FILE="$REPO/keys/bob/ed25519.pem" \
PYTHONPATH="$REPO" \
"$REPO/.venv/bin/uvicorn" aup.interface.api:app \
  --host 127.0.0.1 --port 8001 \
  > "$REPO/data/bob/server.log" 2>&1 &
BOB_PID=$!

# Wait for bob to be ready
for i in {1..20}; do
  if curl -sf "$BOB/health" > /dev/null; then break; fi
  sleep 0.3
done
echo ">> bob is up"
curl -s "$BOB/health"; echo

# ── 2. Sanity-check both DIDs resolve ──────────────────────────────────
echo
echo ">> alice DID doc:"
curl -s "$ALICE/.well-known/did.json" | python3 -m json.tool | head -20
echo
echo ">> bob DID doc:"
curl -s "$BOB/.well-known/did.json"   | python3 -m json.tool | head -20

# ── 3. Alice creates a claim and bundle ─────────────────────────────────
echo
echo ">> alice creates a claim"
CLAIM=$(curl -s -X POST $ALICE/principal/claims -H "Content-Type: application/json" -d '{
  "gloss": "Switching API gateway to envoy reduced p99 latency by 18%.",
  "modality": "assertive",
  "epistemic_method": "observed",
  "confidence_point": 0.9,
  "stability": "fragile",
  "source_description": "datadog APM, week of 2026-05-04"
}')
echo "  $CLAIM"
CID=$(echo "$CLAIM" | python3 -c "import sys,json; print(json.load(sys.stdin)['claim_id'])")

echo
echo ">> alice creates a bundle wrapping that claim"
BUNDLE=$(curl -s -X POST $ALICE/principal/bundles -H "Content-Type: application/json" -d "{\"mode\":\"assertive\",\"claim_ids\":[\"$CID\"],\"label\":\"Latency win\",\"description\":\"Sharing with bob\"}")
echo "  $BUNDLE"
BID=$(echo "$BUNDLE" | python3 -c "import sys,json; print(json.load(sys.stdin)['bundle_id'])")

# ── 4. Alice issues a grant to Bob ──────────────────────────────────────
echo
echo ">> alice issues a grant to bob"
GRANT=$(curl -s -X POST $ALICE/principal/grants -H "Content-Type: application/json" -d "{
  \"audience_principal_id\":\"$BOB_DID\",
  \"bundle_id\":\"$BID\",
  \"can_read\":true,
  \"can_integrate\":true,
  \"purpose\":\"two-node-demo\"
}")
echo "  $GRANT"
GID=$(echo "$GRANT" | python3 -c "import sys,json; print(json.load(sys.stdin)['grant_id'])")

# ── 5. Alice initiates the exchange (probe + offer) ─────────────────────
echo
echo ">> alice initiates exchange"
EX=$(curl -s -X POST $ALICE/principal/exchanges -H "Content-Type: application/json" -d "{
  \"counterparty_id\":\"$BOB_DID\",
  \"bundle_id\":\"$BID\",
  \"grant_id\":\"$GID\",
  \"concept_stubs\":[]
}")
echo "  $EX"

# Give the async network call time to land on Bob and Bob's response to land on Alice
sleep 1

# ── 6. Show audit logs on both sides ────────────────────────────────────
echo
echo ">> alice audit log (most recent first):"
curl -s "$ALICE/principal/audit?limit=10" | python3 -c "
import sys, json
for e in json.load(sys.stdin)[:10]:
    print(f'  {e[\"created_at\"][:19]}  {e[\"event_type\"]:32s}  actor={e[\"actor\"]}')"

echo
echo ">> bob audit log (most recent first):"
curl -s "$BOB/principal/audit?limit=10" | python3 -c "
import sys, json
for e in json.load(sys.stdin)[:10]:
    print(f'  {e[\"created_at\"][:19]}  {e[\"event_type\"]:32s}  actor={e[\"actor\"]}')"

echo
echo ">> bob's server.log (last 12 lines):"
tail -12 "$REPO/data/bob/server.log"

echo
echo "Demo complete. Bob will be stopped on script exit."
