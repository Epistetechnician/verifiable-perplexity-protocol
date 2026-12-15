"""Executable adversarial fraud demonstration for VPP v0.2.

Proves concretely that VPP v0.2 catches 5 real-world benchmark manipulation attacks:
  1. Aggregate Lie Attack (honest leaves, falsified total_nll / BPB) -> Merkle Sum Tree + math check
  2. Loss Capping Attack (capping rare-token NLLs at 8.0 nats) -> Anytime-valid Spot-Check E-Process
  3. Subtle Downward Shaving Attack (shaving 0.05 nats off 25% of tokens under bf16 noise) -> Spot-Check E-Process
  4. Post-Hoc Beacon / Cherry-Picking Attack (using a drand round pre-dating receipt) -> OrderingViolationError
  5. Canary Contamination Attack (model memorizes planted high-entropy canaries) -> Canary Entropy Floor Audit
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .challenge import OrderingViolationError, check_beacon_ordering, parse_iso_utc
from .eprocess import adjudicate_spot_check
from .harness import CANARY_BPB_FLOOR_MICRO
from .merkle import MerkleSumTree
from .scoring import MICRO_SCALE, verify_aggregate_math


@dataclass(frozen=True)
class FraudScenarioResult:
    name: str
    attack_description: str
    defense_layer: str
    caught: bool
    evidence: str


def run_fraud_demo(*, seed: int = 2027) -> list[FraudScenarioResult]:
    rng = random.Random(seed)
    results: list[FraudScenarioResult] = []

    # Generate a realistic synthetic distribution of 4,096 per-position NLLs (heavy-tailed)
    honest_nlls: list[int] = []
    for _ in range(4096):
        # Mixture of typical tokens (~1.8-3.0 nats) and rare tail tokens (up to 16 nats)
        if rng.random() < 0.08:
            val = rng.uniform(8.5, 16.0)
        else:
            val = max(0.05, rng.gauss(2.2, 0.9))
        honest_nlls.append(int(round(val * MICRO_SCALE)))

    mst = MerkleSumTree(honest_nlls)
    total_pos = len(honest_nlls)
    total_sum = mst.total_sum
    total_bytes = total_pos * 4

    # Attack 1: Honest leaves, lied aggregate total_nll (10% lower) in receipt
    lied_sum = int(total_sum * 0.90)
    proof0 = mst.prove(0)
    mst_accepts_lie = MerkleSumTree.verify_proof(
        honest_nlls[0], proof0, mst.root_hex, lied_sum, total_pos
    )
    math_ok, math_msg = verify_aggregate_math(
        total_sum, total_pos, total_bytes, int(round(lied_sum / total_pos)), 500_000
    )
    results.append(
        FraudScenarioResult(
            name="1. Aggregate Lie Attack",
            attack_description="Prover commits honest leaves but reports 10% lower total_nll / BPB in receipt.",
            defense_layer="Merkle Sum Tree (MST) + Receipt Aggregate Math Check",
            caught=(not mst_accepts_lie) and (not math_ok),
            evidence=f"MST proof rejected lied_sum ({lied_sum} != {total_sum}); math check: {math_msg}",
        )
    )

    # Attack 2: Loss Capping Attack (capping NLLs > 8.0 nats during eval, then spot-checked)
    cap_micro = 8 * MICRO_SCALE
    capped_nlls = [min(v, cap_micro) for v in honest_nlls]
    sample_idx = rng.sample(range(total_pos), 256)
    pairs_cap = [(capped_nlls[i], honest_nlls[i]) for i in sample_idx]
    tr_cap = adjudicate_spot_check(pairs_cap, alpha_ppm=1_000, hw_tolerance_micro_nats=5_000)
    results.append(
        FraudScenarioResult(
            name="2. Loss Capping Attack",
            attack_description="Prover secretly caps per-token NLL at 8.0 nats (hiding tail errors).",
            defense_layer="Anytime-Valid Spot-Check E-Process (unbounded tanh betting)",
            caught=tr_cap.rejected,
            evidence=(
                f"verdict={tr_cap.verdict}, max_ln(E)={tr_cap.max_log_e_micro/1e6:.2f} "
                f">= threshold={tr_cap.threshold_log_e_micro/1e6:.2f} (n={tr_cap.samples_evaluated})"
            ),
        )
    )

    # Attack 3: Subtle Downward Shaving Attack (0.05 nats off 25% of tokens + bf16 cross-HW noise)
    shaved_pairs: list[tuple[int, int]] = []
    for i in rng.sample(range(total_pos), 512):
        hw_noise = int(round(rng.gauss(0.0, 2_000)))  # realistic +/- 0.002 nats bf16 cross-GPU jitter
        recomputed = max(0, honest_nlls[i] + hw_noise)
        committed = max(0, honest_nlls[i] - (50_000 if rng.random() < 0.25 else 0))
        shaved_pairs.append((committed, recomputed))
    tr_shave = adjudicate_spot_check(shaved_pairs, alpha_ppm=1_000, hw_tolerance_micro_nats=5_000)
    results.append(
        FraudScenarioResult(
            name="3. Subtle Downward Shaving (+ bf16 HW Noise)",
            attack_description="Prover shaves 0.05 nats off 25% of positions while verifier has +/-0.002 nat GPU drift.",
            defense_layer="Anytime-Valid Spot-Check E-Process (cross-hardware tolerant)",
            caught=tr_shave.rejected,
            evidence=(
                f"verdict={tr_shave.verdict}, max_ln(E)={tr_shave.max_log_e_micro/1e6:.2f} "
                f">= threshold={tr_shave.threshold_log_e_micro/1e6:.2f}, mean_diff=+{tr_shave.mean_diff_micro_nats/1e6:.4f} nats"
            ),
        )
    )

    # Attack 4: Post-Hoc Beacon / Cherry-Picking Attack
    ordering_caught = False
    ordering_evidence = ""
    try:
        receipt_ts = "2027-01-15T12:00:00Z"
        past_beacon_unix = parse_iso_utc("2027-01-15T11:59:30Z")
        check_beacon_ordering(receipt_ts, past_beacon_unix)
    except OrderingViolationError as exc:
        ordering_caught = True
        ordering_evidence = str(exc)
    results.append(
        FraudScenarioResult(
            name="4. Post-Hoc Beacon / Cherry-Picking Attack",
            attack_description="Prover picks an already-published drand round pre-dating receipt timestamp.",
            defense_layer="Strict Commit-Before-Challenge Temporal Ordering",
            caught=ordering_caught,
            evidence=ordering_evidence,
        )
    )

    # Attack 5: Canary Contamination Attack
    memorized_canary_bpb_micro = 420_000  # 0.42 bits/byte on random cryptographic hex strings!
    canary_caught = memorized_canary_bpb_micro < CANARY_BPB_FLOOR_MICRO
    results.append(
        FraudScenarioResult(
            name="5. Canary Contamination Attack",
            attack_description="Model trained on leaked corpus memorizes planted high-entropy hex canaries (0.42 BPB).",
            defense_layer="Synthetic Canary Entropy-Floor Audit",
            caught=canary_caught,
            evidence=(
                f"canary_bpb={memorized_canary_bpb_micro/1e6:.3f} < floor={CANARY_BPB_FLOOR_MICRO/1e6:.3f} -> "
                f"status={'CONTAMINATION_SUSPECTED' if canary_caught else 'CLEAN'}"
            ),
        )
    )

    return results
