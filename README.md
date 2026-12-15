# VPP — Verifiable Perplexity Protocol (T1 Reference Implementation)

Open-source, end-to-end verifiable measurement of pretraining cross-entropy loss.
Design: [`docs/RFC-008.md`](docs/RFC-008.md) ·
Specification: [`SPEC.md`](SPEC.md) · Launch writeup: [`writeup/LAUNCH.md`](writeup/LAUNCH.md)

**Claim ceiling: `MachineAttested-T1-OpenWeight`** — machine-attested execution receipts over open
weights, open corpus, and open harness. No TEE tier, no STARK execution proofs, no on-chain
anchoring yet. Every receipt carries this ceiling in machine-readable form.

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

## First results (2026-12, Modal L40S, total GPU cost $0.26)

| Model | Bits-per-Byte | Mean NLL (nats/tok) | Receipt |
| :--- | :---: | :---: | :--- |
| `Qwen/Qwen2.5-7B` | **0.6599** | 2.2256 | `artifacts/runs/Qwen__Qwen2.5-7B/receipt.json` |
| `Qwen/Qwen2.5-3B` | **0.6919** | 2.3336 | `artifacts/runs/Qwen__Qwen2.5-3B/receipt.json` |
| `Qwen/Qwen3-1.7B-Base` | **0.7224** | 2.4367 | `artifacts/runs/Qwen__Qwen3-1.7B-Base/receipt.json` |
| `Qwen/Qwen2.5-1.5B` | **0.7265** | 2.4504 | `artifacts/runs/Qwen__Qwen2.5-1.5B/receipt.json` |
| `Qwen/Qwen2.5-0.5B` | **0.8146** | 2.7475 | `artifacts/runs/Qwen__Qwen2.5-0.5B/receipt.json` |
| `EleutherAI/pythia-410m` | **0.8780** | 2.8629 | `artifacts/runs/EleutherAI__pythia-410m/receipt.json` |
| `HuggingFaceTB/SmolLM2-135M` | **0.8840** | 2.8572 | `artifacts/runs/HuggingFaceTB__SmolLM2-135M/receipt.json` |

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

## Tests

```bash
python3 -m pytest tests/ -v    # 16/16 passing
```

## Honest limitations

See `SPEC.md` §7. The short version: Ed25519 dev-key trust level (ML-DSA in v0.2), corpus
re-crawl contamination caveat, per-token NLL is tokenizer-dependent (use bits-per-byte),
no TEE/STARK tiers yet, and e-process challenge-round adjudication is specified in RFC-008
but not yet implemented in this harness.
