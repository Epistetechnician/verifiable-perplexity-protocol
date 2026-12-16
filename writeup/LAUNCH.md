# Introducing the Verifiable Perplexity Protocol (VPP)

*An open-source, end-to-end measurement protocol for cross-lab pretraining loss.*

---

## The Moment

Over two weeks in late 2026, pretraining loss moved from an internal training diagnostic to a proposed industry governance metric.

On November 22, 2026, OpenAI Chief Scientist Jakub Pachocki published [*Perplexity and Intelligence*](https://openai.com/index/perplexity-and-intelligence/), releasing base-model log-perplexity for 13 models since GPT-3.5 (~0.99 → GPT-4 at ~0.91 → below 0.8 today, with ~0.76 associated with breakthrough math results), measured on a fixed held-out snapshot of OpenAI's internal codebase. The post explicitly proposed perplexity as a shared cross-lab metric, backed by transparency standards and common development limits.

Two days later, on November 24, METR published [*Interpreting a recent acceleration in pretraining loss*](https://metr.org/blog/2026-11-24-interpreting-a-recent-acceleration-in-pretraining-loss/) (Cotra, Denain, and Cunningham), fitting a breakpoint in February 2026: log-perplexity fell at ~0.022/year from 2022–2025 and ~0.156/year afterward—roughly 7.1× faster—even as benchmark indices such as Epoch ECI showed no comparable jump. On December 4, Anthropic released its own pretraining loss series. As METR noted, the two series were evaluated on different held-out datasets and are not directly comparable.

That non-comparability is the core problem. A shared cross-lab perplexity standard is unfalsifiable without shared, verifiable measurement infrastructure. Today, every load-bearing element of a reported loss number—the evaluation corpus, the tokenization and scoring convention, the model identity, and the execution integrity—is asserted rather than verified.

We are releasing **RFC-008: The Verifiable Perplexity Protocol (VPP)**, an independent, open-source specification and reference implementation built on the Abzu verifiable-substrate stack, designed to make pretraining loss verifiable as a computation anyone can run rather than a relationship anyone must maintain.

---

## What VPP Is

VPP is a commit–run–challenge–verify–adjudicate–anchor pipeline built around five primitives:

- **Post-cutoff corpus commitments:** Evaluation corpora are frozen from data created *after* a model's training cutoff, hash-committed (`BLAKE3-256` Merkle root over canonical document ordering), and versioned. Temporal separation provides contamination resistance by construction without requiring trust in a private data custodian. (For static longitudinal corpora, VPP specifies a separate quorum-custody tier.)
- **A single hash-pinned `ScoringSpec`:** Every corpus version binds one canonical scoring specification—context length, stride, uniform position weighting, fixed-point integer micro-nat quantization (eliminating cross-platform IEEE-754 drift), and **bits-per-byte (BPB)** as the tokenizer-independent primary metric so models with different vocabularies remain comparable. No capping, clipping, or post-hoc exclusion of high-NLL positions is permitted.
- **Commit-before-challenge ordering with public beacon randomness:** Evaluators register a `ModelCommitment` (weights Merkle root for open models; TEE measurement for closed models) to an append-only transparency log *before* challenge randomness exists. Challenge positions are then drawn from a public randomness beacon (`drand`), preventing selective reporting or adaptive position cherry-picking.
- **Anytime-valid e-process adjudication:** Reported mean loss is tested against challenged positions using a sequential, anytime-valid e-process (`abzu-eprocess`). Verification remains statistically valid under arbitrary stopping, partial re-runs, and third-party extensions—certifying *consistency with a public claim*, not model quality.
- **Signed, hash-chained, anchorable receipts:** Every evaluation emits a `VPPReceipt` committing to the per-position NLL Merkle root, `ScoringSpec` hash, corpus root, and adjudication transcript, signed and hash-chained so any third party can verify it offline without permission. The v0.1 reference implementation signs with an Ed25519 development key; post-quantum `ML-DSA` signatures and on-chain anchoring are specified in RFC-008 and land in v0.2.

---

## Why Open Source End-to-End Is Load-Bearing

A common instinct when labs cannot trust each other's self-reported numbers is to designate a neutral third-party evaluator. That does not solve the trust problem; it relocates it one level up—from the labs to the measurer—and concentrates it into a single point of failure.

Partial openness fails for the same reason:

- A **closed eval harness** with open receipts leaves scoring manipulation intact, now laundered through the measurer.
- An **open harness** with a closed prover or verifier turns spot-checks back into assertions.
- A **permissioned transparency log** leaves selective reporting intact at the registry layer.

In VPP, the broker is a *prover*, never a trusted party. The corpus manifest, `ScoringSpec`, eval harness, receipt schema, verifier, Lean 4 e-process proofs, and replication harness are all open source (Apache-2.0). The acceptable number of closed layers in a shared measurement standard is zero.

---

## First Artifact: The T1 Open-Weight Leaderboard

To make the protocol concrete immediately—without waiting for closed-lab participation—our first artifact is a **T1-tier, machine-attested leaderboard for open-weight models** evaluated on the first post-cutoff corpus snapshot. At T1, the entire loop is open: open weights, open corpus, open harness, open receipts. Anyone can re-run the harness and check bitwise digest equality against the published receipts.

**Corpus snapshot v0:** `HuggingFaceFW/fineweb` `CC-MAIN-2025-26` (crawl freeze 2025-06-23, pinned dataset revision `9bb295dd`), 1,400 canonical documents / 4,809,437 UTF-8 bytes, `corpus_merkle_root = 026cf49b9ca02f8e…`. The crawl post-dates the training-data cutoffs of all evaluated models; the one marginal case is Qwen3 (released April 2025, exact cutoff unpublished), flagged in its receipt caveats. All evaluations executed on Modal L40S hardware for a total GPU cost of **$0.26**.

| Rank | Model | Params | Bits-per-Byte (primary) | Mean NLL (nats/tok, diagnostic) | Scored Positions | Receipt Digest (prefix) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `Qwen/Qwen2.5-7B` | 7B | **0.6599** | 2.2256 | 986,610 | `391a3e630911fffb` |
| 2 | `Qwen/Qwen2.5-3B` | 3B | **0.6919** | 2.3336 | 986,610 | `354fabb303105a94` |
| 3 | `Qwen/Qwen3-1.7B-Base` | 1.7B | **0.7224** | 2.4367 | 986,610 | `be93f371e0599550` |
| 4 | `Qwen/Qwen2.5-1.5B` | 1.5B | **0.7265** | 2.4504 | 986,610 | `44e572239b5b8587` |
| 5 | `Qwen/Qwen2.5-0.5B` | 0.5B | **0.8146** | 2.7475 | 986,610 | `51d3b1dfd2f407a5` |
| 6 | `EleutherAI/pythia-410m` | 0.4B | **0.8780** | 2.8629 | 1,020,766 | `f63d1a66bc820617` |
| 7 | `HuggingFaceTB/SmolLM2-135M` | 0.1B | **0.8840** | 2.8572 | 1,029,782 | `67bfd20d79ef3f0d` |

Two things worth noticing in this small table, both of which motivate the protocol design:

1. **Position counts differ across families** (986,610 for Qwen-tokenized models vs 1,020,766 for Pythia vs 1,029,782 for SmolLM2) because different tokenizers slice the same bytes into different numbers of tokens. This is exactly why per-token perplexity is non-comparable across families and bits-per-byte is the primary metric—the byte denominator is invariant.
2. **Every row is independently checkable—and we checked.** Each receipt is Ed25519-signed (v0.1 dev-key trust level), hash-chained, and commits to the per-position NLL Merkle root. We re-ran two models end-to-end and reproduced their Merkle roots **bitwise exactly** (zero micro-nat deviation on identical hardware), executed a live drand-beacon challenge round (64/64 positions verified against the committed root), and quantified the one divergence source we found: unpinned compute dtype costs ~2×10⁻⁴ bits/byte cross-hardware, which v0.2 eliminates by pinning `dtype` in `ScoringSpec`. `python -m vpp verify receipt.json` and `python -m vpp challenge --fetch` are the whole verification procedure.

---

## Honest Limitations

VPP is an independent open-source project currently at demo scale, with no institutional endorsement. The T1 leaderboard's claim ceiling is **`MachineAttested-T1-OpenWeight`**: machine-attested execution receipts over open weights/corpus/harness, reproducible bitwise by anyone, but not yet carrying TEE attestation, STARK execution proofs, on-chain anchoring, or independent third-party replication. Several limitations are structural and should be stated plainly:

- **Post-cutoff corpus drift and continuous training:** Rolling post-cutoff corpora preserve cross-lab comparability at a fixed date, but distributional drift degrades cross-time comparability. Furthermore, if a lab trains continuously on fresh web crawls faster than the corpus cadence, temporal separation weakens and canary/membership-inference auditing becomes load-bearing.
- **TEE trust assumptions (T2):** Closed-weight evaluation relies on hardware enclaves (e.g., Intel TDX `MRTD` attestation binding harness, corpus, weights, and NLL output). This inherits silicon manufacturer root-of-trust and side-channel risks. Every T2 receipt surfaces this caveat in machine-readable form; TEEs are a pragmatic bridge, not a cryptographic terminus.
- **What tiers do not exist yet:** VPP defines five assurance tiers: `T0` (signed self-report under pinned `ScoringSpec`), `T1` (broker-executed open-weight eval), `T2` (TEE-attested closed-weight eval), `T3` (Circle-STARK spot-checks via `abzu-stwo`, viable only at ≤1B scale today), and `T4` (full STARK proof of a frontier eval—~10⁵–10⁶× too expensive, research horizon only). `T2`, `T3` at scale, and `T4` do not exist in production.
- **Loss vs. capability:** Whether pretraining loss remains a reliable proxy for capability is a scientific question outside VPP's scope. VPP certifies measurement integrity; the same commit–challenge–adjudicate machinery works for other per-position scoring functions if the metric evolves.

---

## What's New in VPP v0.2 (Hardened Reference Release)

Before opening VPP to wide public scrutiny, we audited the v0.1 T1 prototype against adversarial provers and closed five structural holes:

- **Merkle Sum Tree (MST) aggregate binding (`nll_sum_merkle_root`):** v0.1's plain Merkle tree bound individual leaves but not their global sum. In v0.2, every internal node commits `(left_hash || right_hash || u128_le(left_sum + right_sum) || u64_le(left_count + right_count))` with odd-node promotion, binding `total_nll_micro_nats` and `total_positions` in $O(1)$.
- **Sublinear $O(k)$ spot-check re-execution (`python -m vpp spot-check`):** Instead of only checking Merkle inclusion against a retained leaf dump, verifiers now map $k$ drand-challenged positions to their $\le k$ source windows, re-run forward passes on *only those windows*, verify MST proofs, and adjudicate cross-hardware consistency using an **anytime-valid e-process** (`vpp/eprocess.py`) designed for unbounded NLLs via a symmetric dead-zone bounded betting martingale (Ville's inequality holds under optional stopping).
- **Tokenizer-independent `ScoringSpec` v0.2:** Replaces `min_window_tokens` with `min_doc_bytes`, pins `dtype` (`bfloat16`/`float32`), records resolved `env_versions`, and uses exact canonical corpus UTF-8 byte accounting so every tokenizer shares the identical BPB denominator.
- **Synthetic canary contamination audit + domain breakdown:** Deterministic high-entropy hex canaries are planted in the committed corpus and checked against an entropy floor (`canary_audit: CLEAN | CONTAMINATION_SUSPECTED`) alongside per-domain BPB metrics.
- **Executable 5-attack fraud demo (`python -m vpp demo-fraud`) + in-browser WebCrypto verifier (`docs/index.html`):** Anyone can run all five adversarial attacks locally in <1 second or verify any signed receipt directly in their browser with WebCrypto Ed25519.

---

## What's New in VPP v0.3 & v0.4 (PQ Hardening + VPP-Closed T1.5)

Beyond v0.2's Merkle Sum Tree and open-weight $O(k)$ spot-checks, **VPP v0.3 and v0.4** close the two remaining real-world trust gaps — long-horizon external anchoring and **closed-weight API evaluation without TEEs**:

- **Triple-Hybrid Post-Quantum Signatures (`Ed25519 + ML-DSA-87 + SLH-DSA-SHA2-128s`):** Every receipt is co-signed with classical Ed25519, NIST FIPS 204 lattice (`ML-DSA-87`), and NIST FIPS 205 stateless hash-based (`SLH-DSA-SHA2-128s`) signatures, so signatures remain unforgeable even if discrete-log or lattice assumptions fall.
- **Offline `drand` Quicknet BLS12-381 & Sigstore Rekor Anchoring:** Verifiers check `drand` quicknet BLS12-381 beacon signatures and RFC-6962 Sigstore Rekor inclusion proofs completely offline — eliminating trust in HTTPS relays or self-reported timestamps.
- **VPP-Closed (T1.5 — Causal Prefix-Only + Censored Top-$K$ Tail Lower-Bound Supermartingale):** Closed-weight APIs do not expose TEEs or model weights, and naive `echo=true` scoring lets an API peek ahead at $x_t$. VPP-Closed sends **only the strict causal prefix $x_{1..t-1}$** (never $x_t$) for `drand`-challenged positions, and handles real-world `top_logprobs=K` API censoring via the exact lower bound:
  $$\text{NLL}_{\text{true}}(x_t) \ge -\ln\left(\min\left(q_{(K)},\; 1 - \sum_{j=1}^K q_{(j)}\right)\right)$$
  Clamping uninformative right-censored tails preserves exact supermartingale validity under Ville's inequality while catching peeking and tail-capping in $O(k)$ queries.
- **3-Layer Privacy & Anti-Fingerprinting Stack (`tools/vpp-tlsn`):** Receipts commit only `BLAKE3(prefix)` and `BLAKE3(target)` (**zero raw private user corpus text**), support rotating unlinkable **`zkAPI`** ephemeral key leases per probe, and ship native Rust **`TLSNotary` (MPC-TLS)** binaries (`vpp-tlsn-notary`, `vpp-tlsn-prover`, `vpp-tlsn-verifier` on `tlsn v0.1.0-beta.1`) that redact `Authorization` headers and `prompt`/`messages` JSON fields before notarization (`artifacts/challenges/HuggingFaceTB__SmolLM2-135M_mpc_tls_live.json`, 16 offline-verified `.tlsn` presentations, Rekor `logIndex=4427905673`).
- **First Live Third-Party Closed-Weight Audit (`gpt-5.6-luna` on `api.openai.com`):** On `https://api.openai.com/v1/chat/completions`, `gpt-5.6-luna` caps `top_logprobs <= 5`, censoring 80–87.5% of real post-cutoff FineWeb tokens. Our live Rekor-anchored T1.5 audit (`artifacts/challenges/openai__gpt-5.6-luna_closed_spotcheck_live.json`, `drand` quicknet round `34857705`, 20 probes: 4 exact + 16 censored tail lower bounds, verdict `CONSISTENT`, Rekor `logIndex=4426898731`) verifies completely offline via `python -m vpp verify-closed` and in-browser at `https://epistetechnician.github.io/verifiable-perplexity-protocol/`.
- **Multi-Domain Post-Cutoff Capability Profile (`web + code + math + canary`, corpus `187f96ffd60a64e9`):** Evaluating the top 4 open-weight models across FineWeb + Python code + recent arXiv math/ML + 16 synthetic canaries on Modal L40S (all triple-hybrid PQ + Rekor-anchored) exposes real domain inversions hidden by scalar web perplexity: `Qwen3-8B-Base` leads overall (`0.5528` BPB; `0.6740` web, `0.3008` code, `0.7560` math), `Qwen2.5-7B` leads on code (`0.2921`), and `Qwen3-4B-Base` (`0.5797` overall) overtakes `OLMo-2-1124-7B` (`0.6134` overall) despite trailing it on web (`0.7053` vs `0.6848`). See `writeup/PAPER.md` and `artifacts/multidomain_leaderboard.json`.

---

## Roadmap and Public Red-Team Invitation

1. ~~Freeze `ScoringSpec` v0.2 and post-cutoff FineWeb corpus with planted canaries~~ (**done** — `63edfd345441a11b`).
2. ~~Publish T1 open-weight leaderboard with MST, triple-hybrid PQ, and Rekor anchoring~~ (**done**).
3. ~~Ship VPP-Closed (T1.5) with live third-party `gpt-5.6-luna` Rekor-anchored audit & live WebCrypto verifier~~ (**done**).
4. **Public red-teaming & production MPC-TLS (`tlsn-prover`) + T2/T3 pilots:** Try to forge a receipt, break the censored-tail e-process, or reproduce our numbers on your own hardware.

We are looking for three kinds of engagement:

- **Adversarial red-teaming:** Try to cheat `python -m vpp verify` or `python -m vpp verify-closed` without detection, or poke holes in the Censored Top-$K$ Tail Lower-Bound Supermartingale in `SPEC.md` §9.
- **Independent replication:** Run `python -m vpp spot-check` or `python -m vpp closed-spot-check` against our HuggingFace artifact mirror (`Episte/vpp-t1-artifacts`) or verify receipts directly in your browser at `https://epistetechnician.github.io/verifiable-perplexity-protocol/`.
- **Lab & eval-org pilots:** If you operate a closed-weight frontier API or run independent model evals, we want to stress-test VPP-Closed (`zkAPI` + `TLSNotary` + causal prefix-only spot-checks) on real workloads.

If perplexity is going to carry weight in how the field paces AI development, the ruler itself should belong to no one.
