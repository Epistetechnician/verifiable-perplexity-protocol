# VPP — Verifiable Perplexity Protocol (v0.4 T1 + T1.5 Closed-API Reference Implementation)

Open-source, end-to-end verifiable measurement of pretraining cross-entropy loss.
Design: [`docs/RFC-008.md`](docs/RFC-008.md) ·
Specification: [`SPEC.md`](SPEC.md) · Technical paper: [`writeup/PAPER.md`](writeup/PAPER.md) · Launch writeup: [`writeup/LAUNCH.md`](writeup/LAUNCH.md) ·
Interactive WebCrypto Verifier: [`docs/index.html`](docs/index.html)

**Claim ceilings:** `MachineAttested-T1-OpenWeight` (open-weight models) and
`APIAttested-T1.5-ClosedWeight` (closed-weight APIs via causal prefix-only auditing, no TEEs).
Every receipt carries its ceiling in machine-readable form.

## What's new in VPP v0.4 (VPP-Closed / T1.5 — Closed APIs Without TEEs)

1. **Causal Prefix-Only Spot-Checking (`vpp/closed_api.py`, `python -m vpp demo-closed-audit`):**
   Audits closed-weight APIs without TEEs or weight access by sending **only the strict causal prefix $x_{1..t-1}$** (never $x_t$) for `drand`-challenged positions $t$, defeating `echo=true` look-ahead peeking information-theoretically.
2. **Exact Censored Tail Lower-Bound E-Process (`censored_nll_lower_bound_micro_nats`):**
   Handles `top_logprobs=K` API censoring with zero false positives and zero drag on exact hits: when $x_t \notin \text{top-}K$, enforces $\text{NLL}_{\text{true}}(x_t) \ge -\ln(\min(q_{(K)}, 1 - \sum_{j=1}^K q_{(j)}))$ inside `SpotCheckEProcess`, catching both subtle peeking (`max_ln(E)=16.1`) and tail-loss capping (`max_ln(E)=17.3`) while keeping honest 33%-censored APIs at `max_ln(E)=0.0`.
3. **3-Layer Privacy & Anti-Fingerprinting Stack:**
   - **Zero corpus leakage:** `ClosedSpotCheckReceipt` commits only `BLAKE3(prefix)` and `BLAKE3(target)` — never raw private user text.
   - **`zkAPI` ephemeral key rotation:** `OpenAICompatibleCausalBackend` accepts a pluggable `key_provider` to rotate unlinkable ZK-leased keys per query.
   - **`TLSNotary` (zkTLS) MPC-TLS crate & adapter (`tools/vpp-tlsn/`, `vpp/tlsn.py`):** Ships native Rust `vpp-tlsn-notary`, `vpp-tlsn-prover`, and `vpp-tlsn-verifier` binaries built on `tlsn v0.1.0-beta.1` (`cargo build --release --manifest-path tools/vpp-tlsn/Cargo.toml`). Passes API keys via `VPP_TLSN_API_KEY`, redacts `Authorization` headers and `prompt`/`messages` JSON fields before notarization (`mode="mpc-tls-verified"`), and falls back explicitly to `redacted-digest-commitment` when no notary binary is configured.
   - Signed with **triple-hybrid Ed25519 + ML-DSA-87 + SLH-DSA**, offline-verified `drand` quicknet **BLS12-381**, and **Sigstore Rekor** anchoring.
   - **Live CLI & Reference Receipts:**
     ```bash
     # Build real Rust TLSNotary MPC-TLS binaries (requires Rust 1.95+):
     cargo build --release --manifest-path tools/vpp-tlsn/Cargo.toml

     # Run VPP-Closed audit with real MPC-TLS proofs:
     python -m vpp closed-spot-check artifacts/runs/HuggingFaceTB__SmolLM2-135M/receipt.json \
       --base-url https://openrouter.ai/api/v1 --zkapi-lease-url <zkapi-url> \
       --tlsn-notary-url 127.0.0.1:7047 --tlsn-notary-pubkey <secp256k1-hex> \
       --tlsn-prover-bin tools/vpp-tlsn/target/release/vpp-tlsn-prover \
       --tlsn-verifier-bin tools/vpp-tlsn/target/release/vpp-tlsn-verifier \
       --pq --anchor

     # Verify offline (including all 16 real .tlsn MPC-TLS presentations):
     VPP_TLSN_CA_CERT_DER=artifacts/challenges/tlsn_smollm2_mpc/local_test_ca.der \
       python -m vpp verify-closed artifacts/challenges/HuggingFaceTB__SmolLM2-135M_mpc_tls_live.json \
       --tlsn-verifier-bin tools/vpp-tlsn/target/release/vpp-tlsn-verifier
     ```
     - **Live `mpc-tls-verified` reference receipt (`tlsn v0.1.0-beta.1`):** `artifacts/challenges/HuggingFaceTB__SmolLM2-135M_mpc_tls_live.json` — 16 real `.tlsn` MPC-TLS presentations (`artifacts/challenges/tlsn_smollm2_mpc/probe_0000..0015.tlsn`, `Authorization` + `prompt` redacted, 16/16 rotating `zkAPI` keys, 13 exact + 3 censored tail lower bounds, `drand` quicknet round `34858768`, triple-hybrid PQ, Rekor `logIndex=4427905673`).
     - **Live third-party closed-model audit (`gpt-5.6-luna`):** `artifacts/challenges/openai__gpt-5.6-luna_closed_spotcheck_live.json` (`https://api.openai.com/v1/chat/completions`, `top_logprobs=5`, `drand` quicknet round `34857705`, 20 causal probes: 4 exact + 16 censored tail lower bounds, triple-hybrid PQ, Rekor `logIndex=4426898731`; baseline receipt Rekor `logIndex=4426891881`: `artifacts/runs/openai__gpt-5.6-luna/receipt.json`).
     - **Live cross-hardware reference receipt:** `artifacts/challenges/HuggingFaceTB__SmolLM2-135M_closed_spotcheck_live.json` (Modal L40S CUDA vs Apple Silicon MPS HTTP API, `drand` quicknet round `34857443`, 32 probes: 25 exact + 7 censored tail lower bounds, 32/32 rotating `zkAPI` leases, triple-hybrid PQ, Rekor `logIndex=4426704447`).

## What's new in VPP v0.3 (Cryptographic Hardening)

1. **Triple-Hybrid Post-Quantum Receipt Signatures (`vpp/pq.py`, `python -m vpp pq-sign`):**
   Receipts can be co-signed with **Ed25519** (classical ECC) + **ML-DSA-87** (NIST FIPS 204, lattice) +
   **SLH-DSA-SHA2-128s** (NIST FIPS 205, stateless hash-based via OpenSSL 3.5+/4.x). Forging a v0.3
   triple-hybrid receipt requires simultaneously breaking elliptic curves, structured lattices, AND
   SHA-256 hash security. All v0.1 and v0.2 Ed25519-only receipts remain 100% backward-compatible.
2. **Offline `drand` Quicknet BLS12-381 Verification (`vpp/challenge.py`):**
   Pins the `drand` quicknet (`bls-unchained-g1-rfc9380`) 96-byte G2 public key and verifies every
   quicknet beacon signature offline (`SHA256(sig) == randomness`, G1/G2 subgroup checks, RFC-9380
   `hash_to_G1`, and BLS12-381 pairing) inside both `fetch_drand_round(..., chain="quicknet")` and
   `verify_challenge_receipt` — eliminating HTTPS relay trust.
3. **Sigstore / Rekor Public Transparency-Log Anchoring (`vpp/rekor.py`, `python -m vpp anchor`):**
   Anchors `SHA256(canonical_json_bytes(receipt))` as a Rekor `hashedrekord` v0.0.1 entry and
   verifies the returned **RFC-6962 Merkle inclusion proof** and checkpoint root completely offline
   inside `python -m vpp verify` (proving receipt existence before any challenge beacon round).

## What's new in VPP v0.2 (Hardening & Frontier Upgrades)

1. **Merkle Sum Tree (MST) aggregate binding (`nll_sum_merkle_root`):** Every internal node hashes
   `(0x03 || left_hash || right_hash || u128_le(left_sum + right_sum) || u64_le(left_count + right_count))`
   with odd-node promotion (no duplication). The root cryptographically binds the exact global NLL sum
   and leaf count in $O(1)$ — closing the aggregate-lie hole where a prover commits honest leaves but
   lies about `total_nll_micro_nats` or `bits_per_byte_micro`.
2. **Sublinear $O(k)$ spot-check re-execution (`python -m vpp spot-check`):** Maps $k$ drand-challenged
   positions to their $\le k$ source windows, re-runs forward passes on *only those windows*, verifies
   every MST proof, and adjudicates cross-hardware consistency with an **anytime-valid e-process**
   (`vpp/eprocess.py`) safe on unbounded NLLs under optional stopping.
3. **Tokenizer-independent `ScoringSpec` v0.2 (`vpp-0.2`):** Replaces `min_window_tokens` with
   `min_doc_bytes`, pins `dtype` (`bfloat16` / `float32`), records resolved `env_versions`
   (`torch`, `transformers`, `tokenizers`, `python`, `blake3`), and uses exact canonical corpus UTF-8
   byte accounting (`total_utf8_bytes`) so every tokenizer is evaluated on the exact same denominator.
4. **Synthetic canary contamination audit + domain breakdown:** `build-corpus --canaries 16` plants
   deterministic high-entropy hex canaries alongside domain-tagged documents (`web`, `canary`, etc.)
   and emits a machine-readable `canary_audit` (`CLEAN` / `CONTAMINATION_SUSPECTED`) in every v0.2 receipt.
5. **Executable 5-attack adversarial fraud suite (`python -m vpp demo-fraud`):** Reproducibly demonstrates on
   synthetic attack vectors how VPP v0.2 catches aggregate lies, tail loss capping, subtle downward shaving
   under bf16 hardware drift, post-hoc drand cherry-picking, and canary memorization (within the T1 threat model).
6. **Zero-trust in-browser WebCrypto verifier (`docs/index.html`):** Interactive static leaderboard +
   client-side Ed25519 signature and exact fixed-point math verifier with one-click tamper simulation.

All v0.1 receipts (`vpp-receipt-0.1`) remain 100% backward-compatible and verifiable.

## What this is

- A hash-committed, post-training-cutoff evaluation corpus (`HuggingFaceFW/fineweb` `CC-MAIN-2025-26`,
  crawl freeze 2025-06-23, pinned dataset revision).
- A single hash-pinned `ScoringSpec`: context 2048 / stride 2048 non-overlapping windows,
  per-position cross-entropy in fixed-point integer micro-nats, **no capping or clipping**,
  with **bits-per-byte as the primary cross-model metric** (tokenizer-independent) and
  per-token NLL as diagnostic only.
- Ed25519-signed, hash-chained `VPPReceipt`s committing to the per-position NLL BLAKE3 Merkle
  root, with inclusion proofs for challenged positions.
- A verification procedure that is a single command, not a trust relationship.

## VPP v0.3 Frontier Open-Weight Leaderboard (Modal L40S, pinned `bfloat16`, 16 planted canaries, Triple-Hybrid PQ + Rekor)

Corpus: `artifacts/corpus/63edfd345441a11b` (`HuggingFaceFW/fineweb` `CC-MAIN-2025-26`, 1,397 web docs + 16 deterministic high-entropy canaries, `4,809,616` UTF-8 bytes). Every receipt commits `nll_merkle_root`, `nll_sum_merkle_root` (Merkle Sum Tree), `env_versions`, `domain_metrics`, `canary_audit`, triple-hybrid `Ed25519 + ML-DSA-87 + SLH-DSA-SHA2-128s` signatures, and a live Sigstore Rekor RFC-6962 inclusion proof.

| Model | Overall BPB | Web BPB | Canary Audit (floor 2.50) | Mean NLL (nats/tok) | Rekor Log Index | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen/Qwen3-8B-Base` | **0.6543** | 0.6497 | 3.644 (`CLEAN`) | 2.1964 | `4427251326` | `artifacts/runs/Qwen__Qwen3-8B-Base/receipt.json` |
| `Qwen/Qwen2.5-7B` | **0.6646** | 0.6600 | 3.626 (`CLEAN`) | 2.2309 | `4426254444` | `artifacts/runs/Qwen__Qwen2.5-7B/receipt.json` |
| `allenai/OLMo-2-1124-7B` | **0.6736** | 0.6689 | 3.682 (`CLEAN`) | 2.2929 | `4427252004` | `artifacts/runs/allenai__OLMo-2-1124-7B/receipt.json` |
| `Qwen/Qwen3-4B-Base` | **0.6844** | 0.6798 | 3.644 (`CLEAN`) | 2.2975 | `4427250281` | `artifacts/runs/Qwen__Qwen3-4B-Base/receipt.json` |
| `Qwen/Qwen2.5-3B` | **0.6966** | 0.6921 | 3.648 (`CLEAN`) | 2.3385 | `4426251652` | `artifacts/runs/Qwen__Qwen2.5-3B/receipt.json` |
| `Qwen/Qwen3-1.7B-Base` | **0.7271** | 0.7226 | 3.648 (`CLEAN`) | 2.4408 | `4426257052` | `artifacts/runs/Qwen__Qwen3-1.7B-Base/receipt.json` |
| `Qwen/Qwen2.5-1.5B` | **0.7312** | 0.7267 | 3.638 (`CLEAN`) | 2.4545 | `4426249866` | `artifacts/runs/Qwen__Qwen2.5-1.5B/receipt.json` |
| `Qwen/Qwen2.5-0.5B` | **0.8192** | 0.8147 | 3.683 (`CLEAN`) | 2.7498 | `4426247813` | `artifacts/runs/Qwen__Qwen2.5-0.5B/receipt.json` |
| `EleutherAI/pythia-410m` | **0.8825** | 0.8782 | 3.716 (`CLEAN`) | 2.8706 | `4426243508` | `artifacts/runs/EleutherAI__pythia-410m/receipt.json` |
| `HuggingFaceTB/SmolLM2-135M` | **0.8885** | 0.8842 | 3.677 (`CLEAN`) | 2.8583 | `4426245421` | `artifacts/runs/HuggingFaceTB__SmolLM2-135M/receipt.json` |

Live cross-hardware $O(k)$ spot-check (`drand` round `6731253`, Modal L40S CUDA `bfloat16` receipt verified on Apple Silicon MPS `bfloat16`): **31 / 1,521 windows re-executed (49.06× sublinear speedup)**, e-process verdict **`CONSISTENT`** (`max_ln(E) = 0.000`, `mean_diff = -0.005421 nats`), signed receipt at `artifacts/challenges/HuggingFaceTB__SmolLM2-135M_spotcheck_round_6731253.json`.

### Multi-Domain Capability Breakdown (`web + code + math + canary`, Modal L40S, Triple-Hybrid PQ + Rekor)

Corpus: `artifacts/corpus/187f96ffd60a64e9` (350 FineWeb `CC-MAIN-2025-26` + 250 `codeparrot-clean-valid` Python + 250 recent arXiv `math.PR`/`math.ST`/`cs.LG` + 16 synthetic canaries; 866 docs, `2,581,410` UTF-8 bytes).

| Model | Overall BPB | Web BPB | Code BPB | Math BPB | Canary BPB | Rekor Log Index | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen/Qwen3-8B-Base` | **0.5528** | **0.6740** | 0.3008 | **0.7560** | 3.646 (`CLEAN`) | `4429633424` | `artifacts/multidomain_runs/Qwen__Qwen3-8B-Base/receipt.json` |
| `Qwen/Qwen2.5-7B` | **0.5554** | 0.6810 | **0.2921** | 0.7755 | 3.632 (`CLEAN`) | `4429625933` | `artifacts/multidomain_runs/Qwen__Qwen2.5-7B/receipt.json` |
| `Qwen/Qwen3-4B-Base` | **0.5797** | 0.7053 | 0.3219 | 0.7844 | 3.646 (`CLEAN`) | `4429631617` | `artifacts/multidomain_runs/Qwen__Qwen3-4B-Base/receipt.json` |
| `allenai/OLMo-2-1124-7B` | **0.6134** | 0.6848 | 0.4188 | 0.8362 | 3.680 (`CLEAN`) | `4429635371` | `artifacts/multidomain_runs/allenai__OLMo-2-1124-7B/receipt.json` |

## Verify a receipt

```bash
cd vpp
python3 -m vpp verify artifacts/runs/Qwen__Qwen2.5-7B/receipt.json
```

This checks the Ed25519 signature over the canonical receipt bytes, the embedded corpus and
scoring-spec commitments, the hash-chain link, and the sample NLL Merkle inclusion proofs.
For arbitrary beacon-challenged positions, use `python3 -m vpp challenge` (see below).

### Run a beacon-derived challenge round

When an evaluation is run with `--dump-leaves`, the full per-position micro-nat NLL array is
retained as `nll_leaves.bin.zst` (+ `nll_leaves_meta.json`). Anyone can then run a commit-challenge
round using public `drand` randomness that strictly post-dates the receipt commitment:

```bash
# Pick a future drand round, poll until published, derive 64 positions, verify proofs:
python3 -m vpp challenge \
  --receipt artifacts/replication/HuggingFaceTB__SmolLM2-135M/receipt.json \
  --leaves artifacts/replication/HuggingFaceTB__SmolLM2-135M/nll_leaves.bin.zst \
  --fetch

# Or challenge against a specific historical drand round (must post-date receipt timestamp):
python3 -m vpp challenge \
  --receipt artifacts/replication/HuggingFaceTB__SmolLM2-135M/receipt.json \
  --leaves artifacts/replication/HuggingFaceTB__SmolLM2-135M/nll_leaves.bin.zst \
  --round <drand_round>
```

This emits a signed `ChallengeReceipt` (`vpp-challenge-0.1`) under `artifacts/challenges/` on a
separate chain head (`artifacts/challenges/chain_head.txt`).

## Reproduce an evaluation end-to-end

```bash
pip install -r requirements.txt   # exact pins of the producing environment

# 1. Rebuild the corpus snapshot (streams from HF, pinned revision; recomputes corpus_merkle_root)
python3 -m vpp build-corpus

# 2. Evaluate a model (forward-only; use a GPU machine for anything above ~1B params)
python3 -m vpp eval --model Qwen/Qwen2.5-0.5B

# 3. Verify the emitted receipt
python3 -m vpp verify artifacts/runs/Qwen__Qwen2.5-0.5B/receipt.json
```

Bitwise reproduction of `nll_merkle_root` requires the same harness version (content-hashed into
`harness_version`), the same pinned corpus snapshot, and deterministic per-window batching as
specified in `SPEC.md` §3. Note that floating-point summation order can vary across GPU
architectures; treat micro-nat equality as a same-hardware property and use the statistical
tolerance discussion in `SPEC.md` when replicating across hardware.

Full artifact set (corpus snapshot `documents.jsonl`, leaf dumps, all receipts) is also mirrored at [huggingface.co/datasets/Episte/vpp-t1-artifacts](https://huggingface.co/datasets/Episte/vpp-t1-artifacts).

## Replication & challenge-round evidence (2026-12-15)

- **Bitwise same-hardware replication:** SmolLM2-135M and pythia-410m re-evaluated on Modal L40S
  reproduced `nll_merkle_root` and all aggregate metrics **bitwise exactly** (zero micro-nat
  deviation). Replication receipts + full leaf dumps in `artifacts/replication/`.
- **Live drand beacon challenge:** round `6730883` (randomness generated after the eval
  commitment, satisfying commit-before-challenge ordering) derived 64 challenge positions for
  the SmolLM2-135M receipt; **64/64 inclusion proofs verified** against the committed NLL
  Merkle root. Artifact: `artifacts/challenges/HuggingFaceTB__SmolLM2-135M_round_6730883.json`.
  Run your own: `python3 -m vpp challenge --receipt <receipt> --leaves <leaves> --fetch`.
  To re-verify the committed challenge artifact offline (no beacon fetch needed — the drand
  round and randomness are embedded in the artifact):

  ```bash
  python3 -c "import json; from vpp.challenge import verify_challenge_receipt; \
    ok, msg = verify_challenge_receipt(json.load(open('artifacts/challenges/HuggingFaceTB__SmolLM2-135M_round_6730883.json'))); \
    print(ok, msg)"
  ```
- **Environment caveat:** v0.1 receipts do not record exact torch/transformers versions, and the Modal image used floating lower bounds. `requirements.txt` pins the producing environment; v0.2 will record resolved package versions inside receipts.
- **Cross-hardware finding:** an fp32/MPS replication diverges from the bf16/L40S original by
  ~2e-4 bits/byte in aggregate — dtype precision is the dominant divergence source, and v0.2
  will pin `dtype` in `ScoringSpec` (see `SPEC.md` §7.5). Rankings are invariant at this scale.

## Run a sublinear $O(k)$ spot-check & adversarial fraud demo

```bash
# 1. Run the 5-attack adversarial fraud demonstration (no GPU required, <1s):
python3 -m vpp demo-fraud

# 2. Sublinear O(k) beacon-driven spot-check re-execution + anytime-valid e-process adjudication:
python3 -m vpp spot-check \
  --receipt artifacts/runs/<model>/receipt.json \
  --corpus-dir artifacts/corpus/<snapshot>/ \
  --leaves artifacts/runs/<model>/nll_leaves.bin.zst \
  --fetch --num-challenges 64

# 3. Verify all tests (v0.1 backward compatibility + v0.2 MST, e-process, canaries, spot-check):
python3 -m pytest tests/ -v    # 31/31 passing
```

## Honest limitations

See `SPEC.md` §7. The short version: Ed25519 dev-key trust level (ML-DSA-87 PQ signatures planned),
corpus re-crawl contamination caveat (mitigated by synthetic canaries and post-cutoff crawls),
per-token NLL is tokenizer-dependent (use bits-per-byte), and T2 (Intel TDX / NVIDIA Confidential
Computing TEE attestation) and T3/T4 (Circle-STARK spot-check / full execution proofs) are specified
in RFC-008 and not yet implemented in this T1 reference harness.
