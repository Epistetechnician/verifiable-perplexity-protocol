#!/usr/bin/env bash
# Mint a live WebPKI-verified mpc-tls-verified VPP-Closed (T1.5) receipt against a public API
# (e.g., https://api.openai.com or https://openrouter.ai) using the native Rust tools/vpp-tlsn binaries.
#
# Usage:
#   export VPP_TLSN_API_KEY="sk-..."   # freshly rotated key, never passed on CLI argv
#   ./scripts/mint_public_mpc_tls.sh \
#     artifacts/runs/openai__gpt-5.6-luna/receipt.json \
#     artifacts/corpus/63edfd345441a11b \
#     artifacts/runs/openai__gpt-5.6-luna/nll_leaves.bin.zst \
#     gpt-5.6-luna \
#     https://api.openai.com
set -euo pipefail

if [[ -z "${VPP_TLSN_API_KEY:-}" ]]; then
  echo "ERROR: set VPP_TLSN_API_KEY in your environment first (never pass secrets via CLI args)." >&2
  exit 1
fi

RECEIPT="${1:-artifacts/runs/openai__gpt-5.6-luna/receipt.json}"
CORPUS_DIR="${2:-artifacts/corpus/63edfd345441a11b}"
LEAVES="${3:-artifacts/runs/openai__gpt-5.6-luna/nll_leaves.bin.zst}"
MODEL="${4:-gpt-5.6-luna}"
BASE_URL="${5:-https://api.openai.com}"
OUT_DIR="artifacts/challenges/tlsn_public_webpki"
OUT_RECEIPT="artifacts/challenges/public_mpc_tls_live.json"

PROVER_BIN="tools/vpp-tlsn/target/release/vpp-tlsn-prover"
VERIFIER_BIN="tools/vpp-tlsn/target/release/vpp-tlsn-verifier"
NOTARY_BIN="tools/vpp-tlsn/target/release/vpp-tlsn-notary"

if [[ ! -x "$PROVER_BIN" || ! -x "$VERIFIER_BIN" || ! -x "$NOTARY_BIN" ]]; then
  echo "Building native Rust tools/vpp-tlsn release binaries..."
  (cd tools/vpp-tlsn && cargo build --release)
fi

mkdir -p "$OUT_DIR"
NOTARY_PORT="${VPP_NOTARY_PORT:-17055}"
NOTARY_LOG="$(mktemp)"
"$NOTARY_BIN" --listen "127.0.0.1:${NOTARY_PORT}" >"$NOTARY_LOG" 2>&1 &
NOTARY_PID=$!
trap 'kill "$NOTARY_PID" 2>/dev/null || true; rm -f "$NOTARY_LOG"' EXIT

for _ in $(seq 1 40); do
  if grep -q '"notary_pubkey_hex"' "$NOTARY_LOG" 2>/dev/null; then
    break
  fi
  sleep 0.1
done

NOTARY_PUBKEY="$(python3 -c 'import json,sys; print(json.loads(open(sys.argv[1]).readline())["notary_pubkey_hex"])' "$NOTARY_LOG")"
echo "Notary listening on 127.0.0.1:${NOTARY_PORT} (pubkey=${NOTARY_PUBKEY:0:16}...)"

python3 -m vpp closed-spot-check \
  --receipt "$RECEIPT" \
  --corpus-dir "$CORPUS_DIR" \
  --leaves "$LEAVES" \
  --base-url "$BASE_URL" \
  --model "$MODEL" \
  --endpoint-mode chat \
  --top-k 5 \
  --num-challenges 16 \
  --chain quicknet \
  --tlsn-notary-url "127.0.0.1:${NOTARY_PORT}" \
  --tlsn-notary-pubkey "$NOTARY_PUBKEY" \
  --tlsn-prover-bin "$PROVER_BIN" \
  --tlsn-verifier-bin "$VERIFIER_BIN" \
  --tlsn-presentations-dir "$OUT_DIR" \
  --pq --anchor \
  --out "$OUT_RECEIPT"

python3 -m vpp verify-closed "$OUT_RECEIPT" \
  --tlsn-verifier-bin "$VERIFIER_BIN" \
  --expected-notary-pubkey "$NOTARY_PUBKEY"

echo "SUCCESS: WebPKI mpc-tls-verified receipt minted & verified -> $OUT_RECEIPT"
