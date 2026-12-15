"""Tests for full NLL leaf retention and beacon-derived challenge rounds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vpp.challenge import (
    DrandBeacon,
    OrderingViolationError,
    check_beacon_ordering,
    derive_challenge_positions,
    execute_challenge,
    verify_challenge_receipt,
)
from vpp.corpus import CorpusCommitment
from vpp.leaves import load_nll_leaves, save_nll_leaves
from vpp.merkle import MerkleTree, encode_u64_le
from vpp.receipts import (
    CLAIM_CEILING,
    RECEIPT_FORMAT,
    load_or_create_keypair,
    read_chain_head,
    save_receipt,
    sign_receipt,
)
from vpp.scoring import ScoringSpec, aggregate_metrics

# Fixed drand mainnet randomness fixture (round 6730869)
FIXED_DRAND_RANDOMNESS = "0968e6c29bc1839b4edcb5f710b39c9e9da8405215d4639a685b2765e108b746"
FIXED_RECEIPT_DIGEST = "11" * 32
FIXED_MERKLE_ROOT = "22" * 32


def _make_signed_receipt(tmp_path: Path, nlls: list[int], timestamp: str) -> tuple[Path, Path, str]:
    spec = ScoringSpec()
    commitment = CorpusCommitment(
        snapshot_date="2025-06-23",
        dataset="HuggingFaceFW/fineweb",
        dataset_config="CC-MAIN-2025-26",
        dataset_revision="0" * 40,
        document_count=1,
        byte_count=100,
        merkle_root="aa" * 32,
        scoring_spec_hash=spec.spec_hash(),
        contamination_note="test",
    )
    tree = MerkleTree([encode_u64_le(v) for v in nlls])
    agg = aggregate_metrics(sum(nlls), len(nlls), len(nlls) * 4)
    key_path = tmp_path / "dev.pem"
    priv, pub = load_or_create_keypair(key_path)
    unsigned = {
        "receipt_format": RECEIPT_FORMAT,
        "corpus_merkle_root": commitment.merkle_root,
        "corpus_commitment": commitment.to_dict(),
        "scoring_spec_hash": spec.spec_hash(),
        "scoring_spec": spec.to_dict(),
        "model": "EleutherAI/pythia-70m",
        "model_revision": "deadbeef" * 5,
        "model_weights_sha256": "bb" * 32,
        "tokenizer_hash": "cc" * 32,
        "harness_version": "dd" * 32,
        "nll_merkle_root": tree.root_hex,
        "total_positions": agg.total_positions,
        "total_utf8_bytes": agg.total_utf8_bytes,
        "total_nll_micro_nats": agg.total_nll_micro_nats,
        "bits_per_byte_micro": agg.bits_per_byte_micro,
        "mean_nll_per_token_micro_nats": agg.mean_nll_per_token_micro_nats,
        "wall_clock_seconds": 1,
        "hardware": "test-cpu",
        "timestamp": timestamp,
        "prev_receipt_digest": None,
        "claim_ceiling": CLAIM_CEILING,
        "caveats": [],
    }
    receipt = sign_receipt(unsigned, priv, pub)
    receipt_path = tmp_path / "receipt.json"
    digest = save_receipt(receipt, receipt_path)
    leaves_path, _ = save_nll_leaves(nlls, tmp_path)
    return receipt_path, leaves_path, digest


def test_leaves_save_load_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    values = [0, 1, 123_456, 2_857_200, 15_000_000, (1 << 40) + 7]
    leaves_path, meta_path = save_nll_leaves(values, tmp_path)
    assert leaves_path.exists()
    assert meta_path.exists()

    loaded = load_nll_leaves(leaves_path, verify_meta=True)
    assert loaded == values

    # Tamper with metadata hash -> must fail
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["uncompressed_blake3"] = "00" * 32
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="BLAKE3 mismatch"):
        load_nll_leaves(leaves_path, verify_meta=True)


def test_position_derivation_determinism() -> None:
    pos_a = derive_challenge_positions(
        FIXED_DRAND_RANDOMNESS,
        FIXED_RECEIPT_DIGEST,
        FIXED_MERKLE_ROOT,
        total_positions=100_000,
        num_challenges=64,
    )
    pos_b = derive_challenge_positions(
        FIXED_DRAND_RANDOMNESS,
        FIXED_RECEIPT_DIGEST,
        FIXED_MERKLE_ROOT,
        total_positions=100_000,
        num_challenges=64,
    )
    assert pos_a == pos_b
    assert len(pos_a) == 64
    assert len(set(pos_a)) == 64
    assert all(0 <= p < 100_000 for p in pos_a)

    # Different randomness must yield different positions
    other_rand = "ff" + FIXED_DRAND_RANDOMNESS[2:]
    pos_c = derive_challenge_positions(
        other_rand,
        FIXED_RECEIPT_DIGEST,
        FIXED_MERKLE_ROOT,
        total_positions=100_000,
        num_challenges=64,
    )
    assert pos_c != pos_a


def test_ordering_violation_detection() -> None:
    # Receipt at 2026-01-01T12:00:00Z (unix 1767268800)
    receipt_ts = "2026-01-01T12:00:00Z"
    receipt_unix = 1767268800

    # Beacon strictly before receipt -> hard fail
    with pytest.raises(OrderingViolationError, match="Ordering violation"):
        check_beacon_ordering(receipt_ts, receipt_unix - 30)

    # Beacon equal to receipt -> hard fail (must strictly post-date)
    with pytest.raises(OrderingViolationError, match="Ordering violation"):
        check_beacon_ordering(receipt_ts, receipt_unix)

    # Beacon after receipt -> OK
    check_beacon_ordering(receipt_ts, receipt_unix + 30)


def test_challenge_roundtrip_and_arbitrary_index_proofs(tmp_path: Path) -> None:
    nlls = [1_000_000 + (i * 7919) % 5_000_000 for i in range(512)]
    receipt_path, leaves_path, target_digest = _make_signed_receipt(
        tmp_path, nlls, timestamp="2026-01-01T12:00:00Z"
    )
    beacon = DrandBeacon(
        round=6_730_869,
        randomness=FIXED_DRAND_RANDOMNESS,
        timestamp_unix=1_767_268_860,  # +60s after receipt
        endpoint="fixture",
    )
    key_path = tmp_path / "dev.pem"
    chain_head = tmp_path / "challenges" / "chain_head.txt"
    out_path = tmp_path / "challenges" / "challenge_1.json"

    ch_receipt, ch_digest = execute_challenge(
        receipt_path,
        leaves_path,
        beacon,
        key_path=key_path,
        chain_head_path=chain_head,
        output_path=out_path,
        num_challenges=64,
    )

    assert ch_receipt.overall_pass is True
    assert ch_receipt.target_receipt_digest == target_digest
    assert len(ch_receipt.derived_positions) == 64
    assert all(r["verified"] for r in ch_receipt.position_results)
    assert read_chain_head(chain_head) == ch_digest

    ok, msg = verify_challenge_receipt(ch_receipt, expected_prev_digest=None, check_prev_digest=True)
    assert ok, msg
    assert msg == ch_digest

    # Tamper with a derived position -> must fail verification
    tampered = ch_receipt.to_dict()
    tampered["derived_positions"] = list(tampered["derived_positions"])
    tampered["derived_positions"][0] = (tampered["derived_positions"][0] + 1) % 512
    ok_tampered, _ = verify_challenge_receipt(tampered)
    assert not ok_tampered
