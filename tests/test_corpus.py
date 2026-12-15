"""Unit tests for corpus commitment and local E2E smoke test with EleutherAI/pythia-70m."""

from pathlib import Path

import pytest

from vpp.corpus import (
    build_corpus_from_documents,
    canonicalize_document,
    load_corpus_snapshot,
)
from vpp.harness import evaluate_model_on_corpus
from vpp.merkle import MerkleProof, MerkleTree, encode_u64_le
from vpp.receipts import verify_receipt


def _synthetic_docs(n: int = 20) -> list[str]:
    base_paragraph = (
        "The Verifiable Perplexity Protocol establishes a reproducible, hash-committed "
        "standard for measuring pretraining cross-entropy across open-weight language models. "
        "Every document is canonicalized in UTF-8 with NFC normalization and evaluated in "
        "non-overlapping context windows without capping or clipping high-loss positions. "
        "Per-position negative log-likelihoods are quantized to integer micro-nats and "
        "committed in a domain-separated BLAKE3 Merkle tree so any third party can spot-check "
        "individual predictions against the signed receipt."
    )
    return [f"Document {i}: " + (" ".join([base_paragraph] * 3)) + "   \n" for i in range(n)]


def test_corpus_canonicalize_and_roundtrip(tmp_path: Path):
    # Combining e + acute accent normalizes to NFC é; trailing whitespace stripped, leading kept
    raw = "  cafe\u0301   \n\t "
    canon = canonicalize_document(raw)
    assert canon == "  caf\u00e9"

    docs = _synthetic_docs(5)
    commitment, snap_dir = build_corpus_from_documents(
        docs,
        tmp_path / "corpus",
        dataset="synthetic/unit",
        dataset_config="v0",
        dataset_revision="0" * 40,
        snapshot_date="2025-06-23",
    )
    loaded_cc, loaded_docs = load_corpus_snapshot(snap_dir)
    assert loaded_cc == commitment
    assert len(loaded_docs) == 5

    # Tampering a document breaks Merkle root verification
    docs_file = snap_dir / "documents.jsonl"
    docs_file.write_text(docs_file.read_text(encoding="utf-8").replace("Document 0", "Document X"), encoding="utf-8")
    with pytest.raises(ValueError, match="Merkle root mismatch"):
        load_corpus_snapshot(snap_dir)


def test_e2e_smoke_pythia_70m(tmp_path: Path):
    """End-to-end local smoke test: synthetic 20-doc corpus -> pythia-70m -> receipt -> verify."""
    docs = _synthetic_docs(20)
    _, snap_dir = build_corpus_from_documents(
        docs,
        tmp_path / "corpus",
        dataset="synthetic/smoke-20",
        dataset_config="v0",
        dataset_revision="0" * 40,
        snapshot_date="2025-06-23",
    )

    run_dir = tmp_path / "runs" / "pythia-70m"
    key_path = tmp_path / "keys" / "dev.pem"
    chain_path = tmp_path / "chain_head.txt"

    result = evaluate_model_on_corpus(
        "EleutherAI/pythia-70m",
        snap_dir,
        output_dir=run_dir,
        key_path=key_path,
        chain_head_path=chain_path,
        device="cpu",
        batch_size=1,
    )

    ok, digest = verify_receipt(result.receipt, expected_prev_digest=None, check_prev_digest=True)
    assert ok
    assert digest == result.receipt_digest
    assert result.receipt.total_positions > 1000
    assert result.receipt.total_utf8_bytes > 4000
    assert 0.1 < (result.receipt.bits_per_byte_micro / 1e6) < 10.0

    # Verify all sample Merkle inclusion proofs
    assert len(result.sample_proofs) >= 2
    for sp in result.sample_proofs:
        leaf = encode_u64_le(sp["nll_micro_nats"])
        proof = MerkleProof.from_dict(sp["proof"])
        assert MerkleTree.verify_proof(leaf, proof, result.receipt.nll_merkle_root)
