"""Comprehensive VPP v0.2 test suite: MST, E-Processes, Canaries, Spot-Check Re-Execution, Fraud Demo."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from vpp.canon import canonical_json_bytes
from vpp.challenge import (
    DrandBeacon,
    execute_spot_check,
    parse_iso_utc,
    verify_challenge_receipt,
)
from vpp.corpus import (
    build_corpus_from_documents,
    generate_synthetic_canaries,
    load_corpus_snapshot_with_domains,
)
from vpp.eprocess import (
    adjudicate_claimed_mean,
    adjudicate_spot_check,
)
from vpp.fraud_demo import run_fraud_demo
from vpp.harness import evaluate_model_on_corpus
from vpp.merkle import MerkleSumProof, MerkleSumTree
from vpp.receipts import RECEIPT_FORMAT_V02, verify_receipt
from vpp.scoring import ScoringSpecV02


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7, 8, 9, 13, 16, 31, 64, 100])
def test_merkle_sum_tree_all_sizes_and_odd_promotion(n: int) -> None:
    vals = [(i * 7919 + 12345) % 10_000_000 for i in range(n)]
    mst = MerkleSumTree(vals)
    assert mst.total_leaves == n
    assert mst.total_sum == sum(vals)

    for idx in sorted({0, n // 2, n - 1}):
        proof = mst.prove(idx)
        rt = MerkleSumProof.from_dict(proof.to_dict())
        assert MerkleSumTree.verify_proof(vals[idx], rt, mst.root_hex, sum(vals), n)
        # Lying about global sum MUST fail
        assert not MerkleSumTree.verify_proof(vals[idx], rt, mst.root_hex, sum(vals) - 1, n)
        # Lying about leaf value MUST fail
        assert not MerkleSumTree.verify_proof(vals[idx] + 1, rt, mst.root_hex, sum(vals), n)
        # Lying about count MUST fail
        assert not MerkleSumTree.verify_proof(vals[idx], rt, mst.root_hex, sum(vals), n + 1)


def test_eprocess_unbounded_nll_safety_and_power() -> None:
    rng = random.Random(42)
    # Honest cross-hardware noise (+/- 0.002 nats) + extreme unbounded outlier (40 nats)
    honest_pairs = []
    for i in range(500):
        base = 40_000_000 if i == 10 else int(rng.uniform(500_000, 6_000_000))
        noise = int(round(rng.gauss(0.0, 2_000)))
        honest_pairs.append((base, max(0, base + noise)))
    tr_honest = adjudicate_spot_check(honest_pairs, alpha_ppm=1_000, hw_tolerance_micro_nats=5_000)
    assert not tr_honest.rejected
    assert tr_honest.verdict == "CONSISTENT"
    # Canonical JSON check (no floats!)
    assert canonical_json_bytes(tr_honest.to_dict())

    # Dishonest prover shaving 0.04 nats off every token
    dishonest_pairs = [(max(0, base - 40_000), base) for base, _ in honest_pairs[:200]]
    tr_fraud = adjudicate_spot_check(dishonest_pairs, alpha_ppm=1_000, hw_tolerance_micro_nats=5_000)
    assert tr_fraud.rejected
    assert tr_fraud.verdict == "FRAUD_DETECTED"

    # Mean consistency e-process catches under-reported claimed mean
    obs = [int(rng.gauss(2_500_000, 400_000)) for _ in range(300)]
    tr_mean_bad = adjudicate_claimed_mean(2_100_000, obs, alpha_ppm=1_000)
    assert tr_mean_bad.rejected


def test_fraud_demo_catches_all_five_attacks() -> None:
    results = run_fraud_demo(seed=2027)
    assert len(results) == 5
    for r in results:
        assert r.caught, f"Attack missed: {r.name} ({r.evidence})"


def test_verify_receipt_rejects_aggregate_math_lie(tmp_path: Path) -> None:
    spec = ScoringSpecV02(dtype="float32", min_doc_bytes=64)
    canaries = generate_synthetic_canaries("ab" * 32, count=2, tokens_per_canary=24)
    web_docs = [
        (
            f"Document {i}: verifiable perplexity measurement requires cryptographic commitments "
            "over every per-position negative log-likelihood leaf and exact byte accounting across tokenizers. "
            * 4,
            "web",
        )
        for i in range(4)
    ]
    commitment, snap_dir = build_corpus_from_documents(
        web_docs + canaries,
        tmp_path / "corpus",
        dataset="test/v02",
        dataset_config="unit",
        dataset_revision="rev1",
        snapshot_date="2027-01-01",
        scoring_spec=spec,
    )
    loaded_comm, loaded_docs = load_corpus_snapshot_with_domains(snap_dir)
    assert loaded_comm.merkle_root == commitment.merkle_root
    assert sum(1 for _, d in loaded_docs if d == "canary") == 2

    # End-to-end v0.2 evaluation + sublinear O(k) spot-check with pythia-70m
    run_dir = tmp_path / "run_v02"
    key_path = tmp_path / "key.pem"
    res = evaluate_model_on_corpus(
        "EleutherAI/pythia-70m",
        snap_dir,
        output_dir=run_dir,
        key_path=key_path,
        spec=spec,
        device="cpu",
        dump_leaves=True,
    )
    r = res.receipt
    assert r.receipt_format == RECEIPT_FORMAT_V02
    assert r.nll_sum_merkle_root is not None and len(r.nll_sum_merkle_root) == 64
    assert r.env_versions is not None and "torch" in r.env_versions
    assert r.domain_metrics is not None and "web" in r.domain_metrics and "canary" in r.domain_metrics
    assert r.canary_audit is not None and r.canary_audit["status"] == "CLEAN"

    ok, _ = verify_receipt(r)
    assert ok

    # Tamper BPB without changing sums -> rejected by math check before signature
    tampered = r.to_dict()
    tampered["bits_per_byte_micro"] = tampered["bits_per_byte_micro"] - 10_000
    ok_bad, msg_bad = verify_receipt(tampered)
    assert not ok_bad
    assert "inconsistency" in msg_bad.lower() or "mismatch" in msg_bad.lower()

    # Sublinear O(k) spot-check re-execution on the v0.2 receipt
    leaves_candidates = list(run_dir.glob("nll_leaves.bin.*"))
    assert leaves_candidates
    leaves_path = leaves_candidates[0]

    future_ts = parse_iso_utc(r.timestamp) + 60
    beacon = DrandBeacon(
        round=999999,
        randomness="cd" * 32,
        timestamp_unix=future_ts,
        endpoint="https://api.drand.sh",
    )
    sc_receipt, sc_digest = execute_spot_check(
        run_dir / "receipt.json",
        snap_dir,
        leaves_path,
        beacon,
        key_path=key_path,
        output_path=tmp_path / "spotcheck.json",
        num_challenges=8,
        device="cpu",
    )
    assert sc_receipt["overall_pass"] is True
    assert sc_receipt["eprocess_transcript"]["verdict"] == "CONSISTENT"
    assert sc_receipt["eprocess_transcript"]["max_abs_diff_micro_nats"] == 0
    ok_sc, msg_sc = verify_challenge_receipt(sc_receipt)
    assert ok_sc and msg_sc == sc_digest

    # Verify strict ordering enforcement in verify_challenge_receipt
    bad_order = dict(sc_receipt)
    bad_order["drand_timestamp"] = "2020-01-01T00:00:00Z"
    ok_ord, msg_ord = verify_challenge_receipt(bad_order)
    assert not ok_ord and "ordering" in msg_ord.lower()
