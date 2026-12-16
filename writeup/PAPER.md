# The Verifiable Perplexity Protocol (VPP): Sublinear, Post-Quantum, and Closed-API Auditing of Pretraining Loss

**Status:** Reference Implementation v0.4 (`MachineAttested-T1-OpenWeight` + `APIAttested-T1.5-ClosedWeight`)  
**Repository:** `https://github.com/Epistetechnician/verifiable-perplexity-protocol`  
**Live Browser Verifier:** `https://epistetechnician.github.io/verifiable-perplexity-protocol/`

---

## Abstract

Pretraining cross-entropy loss has emerged as a candidate cross-lab governance and capability metric, yet published loss trajectories remain non-comparable and unfalsifiable: evaluation corpora, tokenization denominators, scoring conventions, and execution integrity are asserted rather than cryptographically bound. We present the **Verifiable Perplexity Protocol (VPP)**, an open-source commit–run–challenge–verify–adjudicate–anchor protocol with two production assurance tiers:

1. **T1 (Open-Weight):** Binds every per-position negative log-likelihood (NLL) in a **Merkle Sum Tree** (`O(1)` aggregate binding), standardizes a tokenizer-independent UTF-8 **bits-per-byte (BPB)** denominator with pinned compute `dtype`, and enables **sublinear `O(k)` cross-hardware auditing** (~49x speedup) via `drand` quicknet BLS12-381 beacon challenges and an anytime-valid betting e-process valid on unbounded NLLs.
2. **T1.5 / VPP-Closed (Closed-Weight APIs Without TEEs):** Prevents `echo=true` look-ahead peeking on challenged positions using **causal prefix-only spot-checking** (sending only $x_{1..t-1}$, never $x_t$), without claiming to attest internal provider weight identity. Because real closed APIs expose only `top_logprobs=K` (e.g., $K \le 5$ on `gpt-5.6-luna`, censoring 80–87.5% of tokens), we derive an **exact censored top-$K$ tail lower-bound supermartingale** that preserves Ville's inequality under $H_0$ while detecting loss-shaving and tail-capping in $O(k)$ queries. Combining `zkAPI` ephemeral key rotation with a native Rust **TLSNotary MPC-TLS** prover/verifier (`tools/vpp-tlsn`, `tlsn v0.1.0-beta.1`) yields third-party verifiable, API-key- and prompt-redacted receipts with zero raw user corpus disclosure.

Every receipt is co-signed with **triple-hybrid post-quantum signatures** (`Ed25519 + ML-DSA-87 + SLH-DSA-SHA2-128s`) and timestamp-anchored in **Sigstore Rekor** with offline RFC-6962 inclusion proofs. We evaluate 10 open-weight models (`0.1B`–`8B`) on Modal L40S, audit `gpt-5.6-luna` live on `api.openai.com`, and mint the first `mpc-tls-verified` T1.5 receipt with 16 offline-verified `.tlsn` presentations.

---

## 1. Threat Model and Claim Ceilings

A shared perplexity standard faces five concrete adversarial failure modes:

| Attack | Mechanism | VPP Defense |
| :--- | :--- | :--- |
| **A1: Aggregate Lie** | Commit honest per-token NLLs, report a lower headline BPB | `MerkleSumTree` binds `(sum_micro_nats, count)` at every internal node in $O(1)$ |
| **A2: Selective Reporting** | Score multiple corpora/checkpoints, publish only the best | Commit-before-challenge ordering anchored in Sigstore Rekor + post-commitment `drand` quicknet BLS12-381 |
| **A3: Cross-Hardware / Tail Shaving** | Slightly shave NLLs or cap high-loss outliers | Sublinear $O(k)$ re-execution + anytime-valid `SpotCheckEProcess` |
| **A4: Corpus Contamination** | Train on the evaluation corpus | Post-cutoff Common Crawl / arXiv snapshots + planted high-entropy synthetic canaries (`CLEAN` vs `CONTAMINATION_SUSPECTED`) |
| **A5: Closed-API Look-Ahead Peeking** | Inspect $x_t$ during `echo=true` scoring to forge low NLL | Causal prefix-only probes ($x_{1..t-1}$ only) + Censored Top-$K$ Tail Lower-Bound Supermartingale |

VPP encodes its honest claim ceiling inside every receipt:
- **`MachineAttested-T1-OpenWeight`:** Full open loop (weights, corpus, harness, receipts); anyone can replicate bitwise on matching hardware or audit sublinearly across hardware.
- **`APIAttested-T1.5-ClosedWeight`:** Proves a closed API did not peek ahead or shave committed NLLs on challenged positions, without TEEs or exposing private corpora. **Explicit non-goal:** T1.5 does *not* prove internal provider weight identity against a provider silently routing queries to a stronger hidden model (mitigated, not eliminated, by `zkAPI` unlinkable key rotation).

---

## 2. Protocol Architecture (T1 & v0.3 Hardening)

### 2.1 Tokenizer-Independent Scoring (`ScoringSpecV02`)
To compare models across disparate vocabularies (`o200k_base`, Qwen BPE, OLMo, Pythia, SmolLM2), VPP fixes:
- Exact canonical corpus UTF-8 byte count $B$ (NFC-normalized, trailing-whitespace-stripped) as the invariant denominator:
  $$\text{BPB} = \frac{\sum_{i=1}^{N} \text{NLL}_i}{B \ln 2}$$
- Integer **micro-nat quantization** ($\lfloor \text{NLL}_i \cdot 10^6 \rceil \in \mathbb{Z}_{\ge 0}$) and pinned compute `dtype` (`bfloat16` or `float32`).
- Document inclusion by `min_doc_bytes` (never `min_window_tokens`) so every tokenizer evaluates the identical document set.

### 2.2 `O(1)` Aggregate Binding (`MerkleSumTree`)
A plain Merkle tree binds individual leaves but cannot stop an adversary from lying about `total_nll_micro_nats`. VPP v0.2+ commits leaves in a BLAKE3 **Merkle Sum Tree** where each internal node stores:
$$H_{\text{node}} = \text{BLAKE3}(\text{0x01} \parallel H_L \parallel H_R \parallel \text{u128\_le}(S_L + S_R) \parallel \text{u64\_le}(C_L + C_R))$$
with odd-node promotion. Verifying the root simultaneously certifies the exact global sum $S_{\text{root}}$ and position count $C_{\text{root}}$ in $O(1)$.

### 2.3 Anytime-Valid Cross-Hardware Adjudication (`SpotCheckEProcess`)
Given `drand` quicknet-selected positions $t_1, \dots, t_k$, a verifier re-executes only the $\le k$ source windows (a ~49x speedup on 1,521 windows) and computes per-position signed differences $d_j = \text{NLL}_{\text{obs}}(t_j) - \text{NLL}_{\text{claim}}(t_j)$. Because NLLs are unbounded above, naive Hoeffding bounds fail. VPP applies a symmetric dead-zone bounded transformation with hardware tolerance $\tau$:
$$z_j = \text{clip}\!\left(\frac{\max(0, |d_j| - \tau) \cdot \text{sign}(d_j)}{s},\; -1,\; +1\right), \qquad E_m = \prod_{j=1}^{m} (1 + \lambda_j z_j)$$
with predictable ONS/fixed betting fraction $\lambda_j \in [0, 0.5]$. Under $H_0$ (honest cross-hardware drift symmetric within $\tau$), $\mathbb{E}_{H_0}[1 + \lambda_j z_j \mid \mathcal{F}_{j-1}] \le 1$, so $(E_m)$ is a nonnegative supermartingale and Ville's inequality guarantees $\mathbb{P}_{H_0}(\exists m : E_m \ge 1/\alpha) \le \alpha$ under arbitrary optional stopping ($\alpha = 10^{-3} \Rightarrow \ln(1/\alpha) = 6.908$).

### 2.4 Triple-Hybrid PQ Signatures & Offline External Anchoring
Every v0.3/v0.4 receipt is signed with:
1. **Ed25519** (classical ECC, WebCrypto-verifiable in-browser)
2. **ML-DSA-87** (NIST FIPS 204, lattice)
3. **SLH-DSA-SHA2-128s** (NIST FIPS 205, stateless hash-based)

Beacon challenges verify `drand` quicknet **BLS12-381** signatures offline against the pinned 96-byte G2 public key, and timestamps verify **Sigstore Rekor** RFC-6962 Merkle inclusion proofs offline.

---

## 3. VPP-Closed (T1.5): Censored Top-$K$ Tail Lower-Bound Supermartingale

Closed-weight APIs prohibit TEEs and weight inspection. Asking an API to score a document via `echo=true` exposes $x_t$ before the API reports its loss on $x_t$.

**Causal Prefix-Only Spot-Checking** sends *only* $x_{1..t-1}$ to the API and requests next-token `top_logprobs` ($K$ entries). By Shannon's source-coding theorem, an API that has never seen $x_t$ cannot systematically achieve lower cross-entropy on $x_t$ than its true predictive distribution.

### Theorem 1 (Censored Top-$K$ Tail Lower-Bound Supermartingale)
Let $q_{(1)} \ge q_{(2)} \ge \dots \ge q_{(K)}$ be the top-$K$ next-token probabilities returned by the API on prefix $x_{1..t-1}$. If the true token $x_t$ appears in the top-$K$ set, its exact loss is $\ell_{\text{obs}} = -\ln q(x_t)$. Otherwise ($x_t \notin \text{top-}K$), its true probability satisfies both $q(x_t) \le q_{(K)}$ and $q(x_t) \le 1 - \sum_{j=1}^{K} q_{(j)}$, yielding the exact deterministic lower bound:
$$\ell_{\text{lb}}(t) = -\ln\!\left(\min\!\left(q_{(K)},\; 1 - \sum_{j=1}^{K} q_{(j)}\right)\right) \le \ell_{\text{true}}(t).$$
Defining the effective audited loss $\tilde{\ell}(t) = \max(\ell_{\text{claim}}(t), \ell_{\text{lb}}(t))$ when $x_t \notin \text{top-}K$ (and $\ell_{\text{obs}}(t)$ on exact hits) satisfies:
1. **Zero false-positive drift under $H_0$:** Whenever $\ell_{\text{claim}}(t) = \ell_{\text{true}}(t) \ge \ell_{\text{lb}}(t)$, we have $\tilde{\ell}(t) - \ell_{\text{claim}}(t) = 0$ identically on censored positions, preserving $\mathbb{E}_{H_0}[1 + \lambda_j z_j \mid \mathcal{F}_{j-1}] \le 1$ with zero drag on exact hits.
2. **Strict fraud detection under tail-capping or peeking:** Whenever a dishonest prover claims $\ell_{\text{claim}}(t) < \ell_{\text{lb}}(t) - \tau$, the lower-bound violation $d_j = \ell_{\text{lb}}(t) - \ell_{\text{claim}}(t) > \tau$ injects strictly positive betting evidence into $E_m$.

### Privacy & Third-Party Verifiability (`zkAPI` + Rust `TLSNotary`)
- **Zero corpus leakage:** `ClosedSpotCheckReceipt` stores only `BLAKE3(prefix)` and `BLAKE3(target)`.
- **Unlinkable identity:** `ZkApiKeyLeaseProvider` rotates ephemeral keys per probe.
- **Native Rust MPC-TLS (`tools/vpp-tlsn`):** Built on `tlsn v0.1.0-beta.1` (`vpp-tlsn-notary`, `vpp-tlsn-prover`, `vpp-tlsn-verifier`), passing API keys strictly via `VPP_TLSN_API_KEY` and redacting `Authorization`, `prompt`, and `messages` fields before notarization (`mode="mpc-tls-verified"`).

---

## 4. Empirical Evaluation

### 4.1 10-Model Open-Weight T1 Leaderboard (`FineWeb CC-MAIN-2025-26`, 16 Canaries)
Evaluated on Modal L40S (`bfloat16`, corpus `63edfd345441a11b`, `4,809,616` UTF-8 bytes), all 10 receipts triple-hybrid PQ signed and live-anchored to Sigstore Rekor (`CLEAN` on all 16 synthetic canaries):

| Rank | Model | Overall BPB | Web BPB | Canary BPB | Rekor `logIndex` |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `Qwen/Qwen3-8B-Base` | **0.6543** | 0.6497 | 3.635 | `4427251326` |
| 2 | `Qwen/Qwen2.5-7B` | **0.6646** | 0.6600 | 3.626 | `4426254444` |
| 3 | `allenai/OLMo-2-1124-7B` | **0.6736** | 0.6691 | 3.628 | `4427252004` |
| 4 | `Qwen/Qwen3-4B-Base` | **0.6844** | 0.6799 | 3.643 | `4427250281` |
| 5 | `Qwen/Qwen2.5-3B` | **0.6966** | 0.6921 | 3.648 | `4426251652` |
| 6 | `Qwen/Qwen3-1.7B-Base` | **0.7271** | 0.7226 | 3.648 | `4426257052` |
| 7 | `Qwen/Qwen2.5-1.5B` | **0.7312** | 0.7267 | 3.638 | `4426249866` |
| 8 | `Qwen/Qwen2.5-0.5B` | **0.8192** | 0.8147 | 3.683 | `4426247813` |
| 9 | `EleutherAI/pythia-410m` | **0.8825** | 0.8782 | 3.716 | `4426243508` |
| 10 | `HuggingFaceTB/SmolLM2-135M` | **0.8885** | 0.8842 | 3.677 | `4426245421` |

Cross-hardware $O(k)$ spot-check of Modal L40S CUDA `SmolLM2-135M` on Apple Silicon MPS (`drand` round `6731253`): **31 / 1,521 windows re-executed** (49.06x speedup), verdict `CONSISTENT` (`max_ln(E) = 0.000`).

### 4.2 Multi-Domain Capability Breakdown (`web + code + math + canary`)
Evaluated on Modal L40S (`bfloat16`, corpus `187f96ffd60a64e9`: 350 FineWeb `CC-MAIN-2025-26` + 250 `codeparrot-clean-valid` Python + 250 recent `math.PR`/`math.ST`/`cs.LG` arXiv + 16 synthetic canaries; 866 docs / `2,581,410` UTF-8 bytes), all triple-hybrid PQ signed and live-anchored to Sigstore Rekor:

| Rank | Model | Overall BPB | Web BPB | Code BPB | Math BPB | Canary BPB | Rekor `logIndex` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `Qwen/Qwen3-8B-Base` | **0.5528** | **0.6740** | 0.3008 | **0.7560** | 3.646 (`CLEAN`) | `4429633424` |
| 2 | `Qwen/Qwen2.5-7B` | **0.5554** | 0.6810 | **0.2921** | 0.7755 | 3.632 (`CLEAN`) | `4429625933` |
| 3 | `Qwen/Qwen3-4B-Base` | **0.5797** | 0.7053 | 0.3219 | 0.7844 | 3.646 (`CLEAN`) | `4429631617` |
| 4 | `allenai/OLMo-2-1124-7B` | **0.6134** | 0.6848 | 0.4188 | 0.8362 | 3.680 (`CLEAN`) | `4429635371` |

Notice the cross-domain inversion: `OLMo-2-1124-7B` outperforms `Qwen3-4B-Base` on general web prose (`0.6848` vs `0.7053` BPB), but `Qwen3-4B-Base` outperforms `OLMo-2-1124-7B` substantially on Python code (`0.3219` vs `0.4188`) and math/arXiv (`0.7844` vs `0.8362`), flipping the aggregate rank. Meanwhile `Qwen2.5-7B` edges out `Qwen3-8B-Base` on Python code (`0.2921` vs `0.3008`) while `Qwen3-8B-Base` leads on web and math.

### 4.3 Live Closed-API Audits (T1.5)
1. **Live Third-Party OpenAI Audit (`gpt-5.6-luna`):** On `https://api.openai.com/v1/chat/completions`, `gpt-5.6-luna` caps `top_logprobs <= 5`, censoring **80% (16/20)** of challenged FineWeb tokens. With `drand` quicknet round `34857705`, our censored-tail e-process yielded `CONSISTENT` (`max_ln(E) = 0.523` vs `6.908`, Rekor `4426898731`), while simulated `-0.25 nat` shaving raised `max_ln(E)` to `2.682` on the same 20 probes.
2. **Live `mpc-tls-verified` Audit (`tools/vpp-tlsn`, `tlsn v0.1.0-beta.1`):** 16 causal probes against a TLS 1.2 OpenAI-compatible `SmolLM2-135M` server (`drand` round `34858768`, 13 exact + 3 censored tail lower bounds, 16/16 rotating `zkAPI` keys, `max_ln(E) = 0.357`, Rekor `4427905673`), producing 16 offline-verified `.tlsn` presentations (`126.9 KB` total) with zero leaked API keys or prompts.

---

## 5. Reproduction & Public Red-Teaming

```bash
python -m vpp demo-fraud                                      # 5 adversarial attacks in <1s
python -m vpp demo-closed-audit                               # Censored-tail e-process demo
python -m vpp verify artifacts/runs/Qwen__Qwen3-8B-Base/receipt.json
python -m vpp verify-closed artifacts/challenges/openai__gpt-5.6-luna_closed_spotcheck_live.json
```

We invite cryptographers and ML evaluation researchers to attempt receipt forgery, break the censored-tail supermartingale (`SPEC.md` §9), or replicate our Modal L40S receipts independently.
