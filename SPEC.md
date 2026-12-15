# VPP v0.1 — Verifiable Perplexity Protocol Specification (T1 Reference)

This document specifies the v0.1 corpus commitment, scoring mathematics, Merkle commitment, receipt schema, verification procedure, and honest limitations for the Tier-1 (T1) open-weight reference implementation of RFC-008.

---

## 1. Canonical JSON & Digest Discipline

All committed protocol objects (`ScoringSpec`, `CorpusCommitment`, `VPPReceipt`) are serialized to **canonical JSON** before hashing or signing:

- UTF-8 encoding (`ensure_ascii=False`)
- Recursively sorted object keys (`sort_keys=True`)
- No insignificant whitespace (`separators=(",", ":")`)
- **No IEEE-754 floating-point values.** Every measurement is represented as an integer (fixed-point micro-units, scale $10^6$, or integer counts).

Digests use **BLAKE3-256** encoded as 64-character lowercase hexadecimal strings.

---

## 2. Corpus Construction & Commitment (`CorpusCommitment`)

1. **Source selection:** Stream documents in deterministic dataset order from a timestamped Common Crawl snapshot (`HuggingFaceFW/fineweb`, newest available `CC-MAIN-*` config, split `train`, pinned to the HuggingFace dataset repository commit SHA).
2. **Canonicalization:** Each document is Unicode **NFC**-normalized and stripped of trailing whitespace only (`unicodedata.normalize("NFC", text).rstrip()`). Empty documents after canonicalization are skipped.
3. **Target size:** Stream until cumulative non-whitespace character count reaches the target (default `4,000,000` non-whitespace characters).
4. **Merkle commitment:** Compute `d_i = BLAKE3(utf8(doc_i))` for each canonical document `i` and build a domain-separated binary BLAKE3 Merkle tree (§4) over `[d_0, d_1, ...]`. The root is `corpus_merkle_root`.
5. **Offline snapshot:** Stored under `artifacts/corpus/<corpus_merkle_root[:16]>/` as `documents.jsonl` and `manifest.json` so evaluations are reproducible offline and any third party can recompute `corpus_merkle_root`.

### `CorpusCommitment` fields
| Field | Type | Description |
| :--- | :--- | :--- |
| `snapshot_date` | string | ISO-8601 approximate crawl date inferred from `CC-MAIN-YYYY-WW` |
| `dataset` | string | HuggingFace dataset ID |
| `dataset_config` | string | Dataset configuration name (e.g. `CC-MAIN-2025-26`) |
| `dataset_revision` | string | Pinned Git commit SHA of the dataset repository |
| `document_count` | int | Number of canonical documents |
| `byte_count` | int | Total UTF-8 byte length of canonical documents |
| `merkle_root` | hex64 | BLAKE3 Merkle root over per-document BLAKE3 digests |
| `scoring_spec_hash` | hex64 | BLAKE3 digest of canonical `ScoringSpec` |
| `contamination_note` | string | Honest caveat regarding Common Crawl re-crawl overlap |

---

## 3. Scoring Specification (`ScoringSpec`) & Fixed-Point NLL Math

### Frozen v0.1 `ScoringSpec`
```json
{
  "aggregation": "global-sums",
  "capping": "none",
  "context_len": 2048,
  "document_boundary": "independent",
  "first_positions": "all-scored",
  "min_window_tokens": 64,
  "nll_unit": "micro-nats",
  "spec_version": "vpp-0.1",
  "stride": 2048
}
```
`scoring_spec_hash = BLAKE3(canonical_json(ScoringSpec))`.

### Evaluation Procedure
For each document in canonical corpus order:
1. **Tokenization:** Tokenize with the model's own tokenizer using its default special-token behavior (`tokenizer.encode(doc)`). Record `bos_added` per model in run metadata and receipt caveats.
2. **Windowing:** Split token IDs into non-overlapping windows of length `context_len = 2048` (`stride = 2048`). Documents are **never** concatenated across boundaries (`document_boundary = "independent"`). Drop any window with fewer than `min_window_tokens = 64` tokens.
3. **Forward pass & NLL:** Run a single forward pass per window (full-length windows of length 2048 may be batched without padding; shorter trailing windows run at batch size 1 to avoid padding-mask numerical divergence). Upcast logits `logits[:-1]` to `float32` and compute per-position cross-entropy `F.cross_entropy(logits[:-1].float(), input_ids[1:], reduction="none")` in nats, with **no capping or clipping**.
4. **Fixed-point quantization:** Quantize each position's NLL $x_t$ to an integer micro-nat value:
   $$u_t = \max\left(0, \mathrm{round}(x_t \cdot 10^6)\right) \in \mathbb{Z}_{\ge 0}$$
5. **Exact UTF-8 byte accounting:** In a window of token IDs `w[0..L-1]`, position `t` predicts target token `w[t+1]`, so the scored target tokens are `w[1..L-1]`. The scored byte count for the window is:
   $$\mathrm{bytes}(w) = \mathrm{len}\!\left(\mathrm{utf8}\!\left(\mathrm{tokenizer.decode}(w[1:], \mathrm{skip\_special\_tokens}=\mathrm{False})\right)\right)$$
   This method is uniform across BPE, byte-level BPE, and Unigram tokenizers without relying on fast-tokenizer offset mappings.
6. **Global aggregation:** Accumulate exact integer sums across all scored windows:
   - `total_positions` $= \sum |w| - 1$
   - `total_nll_micro_nats` $= \sum u_t$
   - `total_utf8_bytes` $= \sum \mathrm{bytes}(w)$
   - `mean_nll_per_token_micro_nats` $= \mathrm{round}(\text{total\_nll\_micro\_nats} / \text{total\_positions})$
   - `bits_per_byte_micro` $= \mathrm{round}\!\left(\frac{\text{total\_nll\_micro\_nats}}{\text{total\_utf8\_bytes} \cdot \ln 2}\right)$

**Primary cross-model metric:** `bits_per_byte` (`bits_per_byte_micro / 1e6`), which is tokenizer-independent. `mean_nll_per_token` is secondary/diagnostic only.

---

## 4. Domain-Separated BLAKE3 Merkle Tree

Used for both `corpus_merkle_root` and `nll_merkle_root`:
- **Leaf hash:** `BLAKE3(0x00 || leaf_bytes)`
- **Internal node hash:** `BLAKE3(0x01 || left_32 || right_32)`
- **Odd level width:** Duplicate the last node (`right = left`)
- **Empty tree:** `BLAKE3(b"")`
- **NLL leaf encoding:** 8-byte little-endian unsigned integer (`struct.pack("<Q", u_t)`).

An inclusion proof for leaf index `i` is the list of `(side, sibling_hex)` pairs (`side` $\in \{\text{"L"}, \text{"R"}\}$) from leaf to root. Verification hashes `leaf_bytes` with `0x00` and folds siblings upward with `0x01`, checking equality with `nll_merkle_root`.

### Full NLL Leaf Retention (`--dump-leaves`)
To enable post-hoc Merkle proof generation for arbitrary challenged positions, `python -m vpp eval --dump-leaves` retains the complete per-position leaf array:
- **Binary file:** `nll_leaves.bin.zst` (Zstandard level 3) or `nll_leaves.bin.gz` (gzip fallback if `zstandard` is unavailable). Uncompressed payload is the exact concatenation of `struct.pack("<Q", u_t)` for $t = 0, \dots, \text{total\_positions}-1$ in evaluation order.
- **Metadata file:** `nll_leaves_meta.json` containing `leaf_count`, `encoding` (`"u64-le"`), `compression` (`"zstd"` or `"gzip"`), `filename`, `uncompressed_bytes`, and `uncompressed_blake3` (BLAKE3-256 hex digest of the uncompressed byte stream).

---

## 5. Receipt Schema (`VPPReceipt`, `vpp-receipt-0.1`)

| Field | Type | Description |
| :--- | :--- | :--- |
| `receipt_format` | string | `"vpp-receipt-0.1"` |
| `corpus_merkle_root` | hex64 | Matches `corpus_commitment.merkle_root` |
| `corpus_commitment` | object | Embedded `CorpusCommitment` |
| `scoring_spec_hash` | hex64 | Matches `BLAKE3(canonical_json(scoring_spec))` |
| `scoring_spec` | object | Embedded `ScoringSpec` |
| `model` | string | HuggingFace model ID |
| `model_revision` | string | Resolved HuggingFace commit SHA |
| `model_weights_sha256` | hex64 | SHA-256 of sorted `filename:sha256\n` lines over loaded weight files |
| `tokenizer_hash` | hex64 | BLAKE3 of `tokenizer.json` bytes (or canonical fallback metadata) |
| `harness_version` | hex64 | BLAKE3 content hash of all `.py` files in the `vpp/` package |
| `nll_merkle_root` | hex64 | BLAKE3 Merkle root of all per-position micro-nat NLLs |
| `total_positions` | int | Total scored token positions |
| `total_utf8_bytes` | int | Total scored UTF-8 bytes |
| `total_nll_micro_nats` | int | Exact integer sum of per-position micro-nats |
| `bits_per_byte_micro` | int | Primary metric in micro-bits per byte |
| `mean_nll_per_token_micro_nats` | int | Diagnostic mean NLL per token in micro-nats |
| `wall_clock_seconds` | int | Rounded integer wall-clock duration |
| `hardware` | string | Execution hardware identifier (e.g. `"modal-l40s"`) |
| `timestamp` | string | UTC ISO-8601 timestamp |
| `prev_receipt_digest` | hex64\|null | BLAKE3 digest of previous signed receipt in chain (`null` for genesis) |
| `signature` | hex128 | Ed25519 signature over canonical JSON of receipt excluding `signature` |
| `pubkey_hex` | hex64 | Raw 32-byte Ed25519 public key |
| `claim_ceiling` | string | `"MachineAttested-T1-OpenWeight"` |
| `caveats` | list[str] | Machine-readable caveats |

---

## 6. Verification Procedure

Given a `receipt.json` (and optional `nll_proofs.json`):
1. Check `receipt_format == "vpp-receipt-0.1"`.
2. Verify `corpus_commitment.merkle_root == corpus_merkle_root`.
3. Recompute `BLAKE3(canonical_json(scoring_spec))` and verify equality with `scoring_spec_hash`.
4. If verifying a ledger chain, check `prev_receipt_digest` equals the BLAKE3 digest of the preceding signed receipt.
5. Remove `signature`, serialize remaining fields to canonical JSON, and verify the Ed25519 signature under `pubkey_hex`.
6. For any challenged position `i`, verify its `(nll_micro_nats, proof)` against `nll_merkle_root`.

CLI: `python -m vpp verify path/to/receipt.json`.

---

## 6.1 Beacon-Derived Challenge Round (`vpp-challenge-0.1`)

Implements RFC-008 §5 Phase 3 (Commit–Challenge):

1. **Public Randomness (drand):** Fetch round `r` from `https://api.drand.sh/public/<r>` (alternate: `https://drand.cloudflare.com/public/<r>`). Network failures are hard errors — **never** fall back to local randomness.
2. **Strict Temporal Ordering:** Compute the beacon round's UTC timestamp $t_{\text{beacon}} = t_{\text{genesis}} + (r - 1) \cdot \text{period}$ (drand mainnet: $t_{\text{genesis}} = 1595431050$, $\text{period} = 30\text{s}$). Require $t_{\text{beacon}} > t_{\text{receipt}}$; otherwise abort with an `OrderingViolationError`. Commitment must strictly precede challenge.
3. **Deterministic Position Derivation:** Derive $k = \min(\text{num\_challenges}, N)$ (default $k = 64$) distinct positions in $[0, N)$ where $N = \text{total\_positions}$:
   - $\text{seed} = \text{BLAKE3}(\text{drand\_randomness\_bytes} \mathbin{\|} \text{receipt\_digest\_bytes} \mathbin{\|} \text{nll\_merkle\_root\_bytes})$ (32 bytes).
   - Stream bytes from $\text{SHAKE256}(\text{seed})$, reading 8-byte little-endian unsigned integers $v \in [0, 2^{64})$ sequentially.
   - **Unbiased rejection sampling without replacement:** Let $L = 2^{64} - (2^{64} \bmod N)$. Reject $v$ if $v \ge L$. Otherwise let $p = v \bmod N$; reject if $p$ is already selected, else append $p$. Repeat until $k$ distinct positions are collected.
4. **Proof Generation & Verification:** Load the retained `nll_leaves.bin.zst` (verifying `nll_leaves_meta.json`), rebuild the Merkle tree, generate an inclusion proof for each derived position $p$, and verify it against `nll_merkle_root`.
5. **Challenge Receipt (`ChallengeReceipt`, `vpp-challenge-0.1`):** Signed with the Ed25519 key and hash-chained via a separate chain head (default `artifacts/challenges/chain_head.txt`) so the main evaluation ledger is untouched.

| Field | Type | Description |
| :--- | :--- | :--- |
| `receipt_format` | string | `"vpp-challenge-0.1"` |
| `target_receipt_digest` | hex64 | Canonical BLAKE3 digest of the target `VPPReceipt` |
| `target_model` | string | Model ID from the target receipt |
| `target_nll_merkle_root` | hex64 | `nll_merkle_root` from the target receipt |
| `target_total_positions` | int | `total_positions` from the target receipt |
| `target_receipt_timestamp` | string | UTC ISO-8601 `timestamp` of the target receipt |
| `drand_round` | int | drand beacon round number |
| `drand_randomness` | hex64 | 32-byte drand `randomness` field |
| `drand_timestamp` | string | UTC ISO-8601 timestamp of `drand_round` |
| `num_challenges` | int | Number of challenged positions (default 64) |
| `derived_positions` | list[int] | Deterministic list of challenged leaf indices |
| `position_results` | list[object] | Per-position `{position, nll_micro_nats, verified}` entries |
| `overall_pass` | bool | `true` iff all challenged proofs and root match |
| `timestamp` | string | UTC ISO-8601 timestamp of challenge execution |
| `prev_challenge_digest` | hex64\|null | BLAKE3 digest of previous `ChallengeReceipt` in challenge chain |
| `signature` | hex128 | Ed25519 signature over canonical JSON excluding `signature` |
| `pubkey_hex` | hex64 | Raw 32-byte Ed25519 public key |
| `claim_ceiling` | string | `"MachineAttested-T1-OpenWeight"` |

CLI: `python -m vpp challenge --receipt <receipt.json> --leaves <nll_leaves.bin.zst> --fetch` (or `--round <drand_round>`).

---

## 7. Honest Limitations (v0.1)

1. **Corpus contamination caveat:** Common Crawl `CC-MAIN-2025-26` re-crawls evergreen web pages that existed before 2025; temporal separation is strong for newly published text but does not guarantee zero overlap with older unchanged pages.
2. **Per-token NLL is tokenizer-dependent:** Only `bits_per_byte` is comparable across models with different tokenizers. Even `bits_per_byte` can exhibit minor boundary effects when `tokenizer.decode(w[1:])` drops or normalizes special tokens.
3. **Ed25519 dev key trust level:** v0.1 signs receipts with a local Ed25519 development key (`keys/vpp_dev_ed25519.pem`). Post-quantum ML-DSA-87 signatures and on-chain anchoring are future work.
4. **Cross-hardware floating-point drift:** Per-position NLLs are computed in `float32` and quantized to integer micro-nats, but GPU floating-point non-associativity means bitwise equality of `nll_merkle_root` is a same-hardware property. Cross-hardware replication should expect per-position deviations on the order of `float32` epsilon; statistically, aggregate metrics (`bits_per_byte`, `mean_nll_per_token`) reproduced within ~2e-4 bits/byte in measured cross-hardware replication (see item 5) — dominated by dtype precision rather than hardware. A formal cross-hardware tolerance band is future work; v0.1 replications should report their `hardware` string and compare aggregates, not just roots.
5. **Compute dtype is recorded but not pinned:** v0.1 records `model_dtype` in receipt caveats (all leaderboard runs used `bfloat16` on L40S) but does not mandate a dtype in `ScoringSpec`. Replication testing showed same-hardware bf16→bf16 reproduction is bitwise exact (zero micro-nat deviation), while cross-hardware fp32-on-MPS vs bf16-on-L40S diverges by ~2e-4 bits/byte in aggregate — dtype precision, not hardware per se, is the dominant divergence source. v0.2 will pin `dtype` in `ScoringSpec` and treat unpinned-dtype receipts as non-bitwise-replicable.
6. **Execution environment not recorded in receipts:** v0.1 receipts record `hardware` and `model_dtype` (in caveats) but not resolved torch/transformers/CUDA versions, and the Modal worker image specified floating lower bounds rather than exact pins. Bitwise replication therefore depends on environment details external to the receipt. v0.2 will embed resolved package versions and container image digests in every receipt.
7. **No TEE (T2) and no STARK proofs (T3):** v0.1/v0.2 is a T1 open-weight machine-attested reference implementation; anyone can independently re-run the open harness (or run $O(k)$ spot-check re-execution) on the open corpus and weights to reproduce the Merkle root and metrics, but TEE / STARK execution proofs are not yet attached.

---

## 8. VPP v0.2 Protocol Extensions (Backward-Compatible with v0.1)

VPP v0.2 closes five structural gaps in v0.1 while keeping all `vpp-receipt-0.1` and `vpp-challenge-0.1` artifacts verifiable.

### 8.1 Domain-Separated Merkle Sum Tree (MST, `nll_sum_merkle_root`)
To cryptographically bind `total_nll_micro_nats` and `total_positions` in $O(1)$ without downloading all leaves:
- **Leaf node:** `H = BLAKE3(0x02 || u64_le(u_t))`, `sum = u_t`, `count = 1`.
- **Internal node:** `sum = left.sum + right.sum`, `count = left.count + right.count`,
  `H = BLAKE3(0x03 || left.H || right.H || u128_le(sum) || u64_le(count))`.
- **Odd level width:** Promote the trailing node unchanged (no duplication, preserving exact subtree sums and counts).
- **Proof verification:** Given `(leaf_value, proof, expected_root, expected_total_sum, expected_total_count)`, fold sibling `(side, sibling_hash, sibling_sum, sibling_count)` upward and assert equality of `(root_hash, total_sum, total_count)`.

### 8.2 `ScoringSpec` v0.2 (`vpp-0.2`) & Exact Corpus Byte Accounting
- Replaces tokenizer-dependent `min_window_tokens` with tokenizer-independent `min_doc_bytes` (default `256` UTF-8 bytes) so every model scores the exact same set of documents.
- Pins `dtype` (`"bfloat16"` or `"float32"`) inside `ScoringSpec` (hashed into `scoring_spec_hash`).
- Sets `byte_accounting = "exact-corpus-utf8"`: every model's BPB denominator is the exact UTF-8 byte length of the eligible canonical documents (`total_utf8_bytes`), eliminating special-token decode drift and `w[0]`-drop bias.
- Records resolved runtime versions in `env_versions` (`python`, `torch`, `transformers`, `tokenizers`, `blake3`, `platform`).
- Strict aggregate math check inside `verify_receipt`: rejects any receipt whose `bits_per_byte_micro` or `mean_nll_per_token_micro_nats` disagrees with exact integer arithmetic over `(total_nll_micro_nats, total_positions, total_utf8_bytes)`.

### 8.3 Domain-Tagged Corpora & Synthetic Canary Contamination Audit
- `documents.jsonl` supports per-document `domain` tags (default `"web"`; synthetic canaries tagged `"canary"`).
- `generate_synthetic_canaries(seed_hex, count, tokens_per_canary)` deterministically plants high-entropy hex strings derived via `SHAKE256`.
- v0.2 receipts report per-domain `domain_metrics` and a machine-readable `canary_audit` comparing canary BPB against an entropy floor (`2.5` BPB default -> `"CLEAN"` vs `"CONTAMINATION_SUSPECTED"`).

### 8.4 Sublinear $O(k)$ Spot-Check Re-Execution (`vpp-spotcheck-0.2`) & Anytime-Valid E-Process
- `python -m vpp spot-check` fetches a post-commitment drand beacon (supporting both `mainnet` and `quicknet` chain metadata, enforcing `t_beacon > t_receipt` and `overall_pass == True` inside `verify_challenge_receipt`), derives $k$ challenged positions, maps them to their $\le k$ source windows, and re-runs forward passes on *only those windows*.
- Each challenged position is verified against the MST (`nll_sum_merkle_root`) and fed into `SpotCheckEProcess` (`vpp/eprocess.py`):
  - Uses a symmetric dead-zone odd-monotone transform $z_t \in (-1, 1)$ with cross-hardware tolerance $\epsilon_{\text{hw}}$ and predictable Empirical-Bernstein / Kelly betting $\lambda_t \in [0, 0.75]$.
  - Valid on **unbounded** per-token NLLs ($x_t \in [0, \infty)$) without clipping or sub-Gaussian assumptions; by Ville's inequality, $P_{H_0}(\exists n : E_n \ge 1/\alpha) \le \alpha$ under arbitrary optional stopping.
  - Emits an integer-only canonical JSON `EProcessTranscript` (`CONSISTENT` vs `FRAUD_DETECTED`).

### 8.5 Executable Adversarial Fraud Demonstration
`python -m vpp demo-fraud` reproduces five attacks end-to-end and asserts every attack is caught:
1. Aggregate lie (honest leaves, -10% reported BPB) -> caught by MST + aggregate math check.
2. Tail loss capping (capping NLL at 8.0 nats) -> caught by `SpotCheckEProcess`.
3. Subtle downward shaving under $\pm 0.002$ nat bf16 hardware noise -> caught by `SpotCheckEProcess`.
4. Post-hoc drand beacon cherry-picking -> caught by strict temporal ordering check.
5. Synthetic canary memorization -> caught by `canary_audit` entropy floor.

---

## 9. VPP-Closed (v0.4 / T1.5: Privacy-Preserving Closed-API Auditing Without TEEs)

Claim ceiling: `APIAttested-T1.5-ClosedWeight` (`vpp/closed_api.py`, `receipt_format = "vpp-closed-spotcheck-0.4"`).

### 9.1 Information-Theoretic Anti-Peeking (Causal Prefix-Only Spot-Checks)
During bulk `echo=true` scoring, a closed API receives $x_{1..T}$ at once and could peek ahead at $x_t$ to report fake low loss. For $k$ post-commitment `drand` quicknet BLS12-381 challenged positions $t$, the auditor sends **only the strict causal prefix $x_{1..t-1}$** (never $x_t$) and requests `top_logprobs = K`. By Shannon's source-coding theorem, no API can systematically beat its true predictive cross-entropy on an unseen token $x_t$.

### 9.2 Censored Tail Lower-Bound Supermartingale Theorem
Closed APIs return only top-$K$ next-token probabilities $q_{(1)} \ge \dots \ge q_{(K)}$:
- If $x_t \in \text{top-}K$: exact causal NLL is $\text{NLL}_{\text{obs}}(x_t) = -\ln q(x_t)$.
- If $x_t \notin \text{top-}K$: the true NLL satisfies the exact lower bound
  $$\text{NLL}_{\text{true}}(x_t) \ge \text{NLL}_{\text{lb}} = -\ln\!\Big(\min\big(q_{(K)},\; 1 - \sum_{j=1}^K q_{(j)}\big)\Big).$$
Feeding $\text{obs}_{\text{ep}} = \text{NLL}_{\text{obs}}$ for top-$K$ hits and $\text{obs}_{\text{ep}} = \max(\text{NLL}_{\text{claimed}}, \text{NLL}_{\text{lb}})$ for right-censored tail tokens into `SpotCheckEProcess` preserves exact supermartingale validity ($\mathbb{E}_{H_0}[1 + \lambda_t z_t \mid \mathcal{F}_{t-1}] \le 1$, zero false-positive inflation, zero drag on exact hits) while catching both subtle peeking and tail-loss capping.

### 9.3 Three-Layer Privacy & Attribution Stack
1. **Unlinkable Audit Identity (`zkAPI`):** Pluggable `key_provider` rotates ephemeral ZK-leased API keys (e.g., `ethereum/zkapi` OpenRouter leases) per query so providers cannot fingerprint benchmark auditor accounts.
2. **Zero Corpus Leakage:** `ClosedSpotCheckReceipt` stores only `BLAKE3(prefix_utf8)` and `BLAKE3(target_token_utf8)` — zero raw user corpus text is published.
3. **Verifiable Transcripts (`tlsn_attestation`):** Optional `TLSNotary` (zkTLS) attestation hook binds server-returned logprobs while redacting API keys and private prompt bytes.
4. **Honest Ceiling:** Proves the API did not peek ahead or shave NLL on challenged positions; does not prove internal weight identity (a provider could theoretically serve a stronger hidden model).

