"""Unit tests for VPPReceipt Ed25519 sign/verify and hash-chaining."""

from pathlib import Path

from vpp.corpus import CorpusCommitment
from vpp.receipts import (
    CLAIM_CEILING,
    RECEIPT_FORMAT,
    load_or_create_keypair,
    sign_receipt,
    utc_now_iso,
    verify_receipt,
)
from vpp.scoring import ScoringSpec


def _sample_unsigned(prev_digest: str | None = None) -> dict:
    spec = ScoringSpec()
    cc = CorpusCommitment(
        snapshot_date="2025-06-23",
        dataset="synthetic/test",
        dataset_config="default",
        dataset_revision="0" * 40,
        document_count=20,
        byte_count=10000,
        merkle_root="a" * 64,
        scoring_spec_hash=spec.spec_hash(),
        contamination_note="synthetic fixture",
    )
    return {
        "receipt_format": RECEIPT_FORMAT,
        "corpus_merkle_root": cc.merkle_root,
        "corpus_commitment": cc.to_dict(),
        "scoring_spec_hash": spec.spec_hash(),
        "scoring_spec": spec.to_dict(),
        "model": "EleutherAI/pythia-70m",
        "model_revision": "1" * 40,
        "model_weights_sha256": "2" * 64,
        "tokenizer_hash": "3" * 64,
        "harness_version": "4" * 64,
        "nll_merkle_root": "5" * 64,
        "total_positions": 1000,
        "total_utf8_bytes": 4000,
        "total_nll_micro_nats": 2_500_000_000,
        "bits_per_byte_micro": 901_684,
        "mean_nll_per_token_micro_nats": 2_500_000,
        "wall_clock_seconds": 3,
        "hardware": "test-cpu",
        "timestamp": utc_now_iso(),
        "prev_receipt_digest": prev_digest,
        "claim_ceiling": CLAIM_CEILING,
        "caveats": ["test caveat"],
    }


def test_receipt_sign_verify_and_tamper_detection(tmp_path: Path):
    key_path = tmp_path / "dev_key.pem"
    priv, pub_hex = load_or_create_keypair(key_path)
    # Reloading same key returns identical pubkey
    _, pub_hex_2 = load_or_create_keypair(key_path)
    assert pub_hex == pub_hex_2

    r1 = sign_receipt(_sample_unsigned(prev_digest=None), priv, pub_hex)
    ok, d1 = verify_receipt(r1, expected_prev_digest=None, check_prev_digest=True)
    assert ok
    assert d1 == r1.digest()

    # Chain second receipt
    r2 = sign_receipt(_sample_unsigned(prev_digest=d1), priv, pub_hex)
    ok2, d2 = verify_receipt(r2, expected_prev_digest=d1, check_prev_digest=True)
    assert ok2
    assert d2 != d1

    # Tampering any field must fail signature check
    tampered = r2.to_dict()
    tampered["bits_per_byte_micro"] -= 1
    ok_t, _ = verify_receipt(tampered)
    assert not ok_t

    # Wrong prev_receipt_digest fails chain check
    ok_c, _ = verify_receipt(r2, expected_prev_digest="f" * 64, check_prev_digest=True)
    assert not ok_c
