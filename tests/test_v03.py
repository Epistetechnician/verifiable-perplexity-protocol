"""VPP v0.3 cryptographic hardening tests:
- Triple-hybrid post-quantum signatures: Ed25519 + ML-DSA-87 (FIPS 204) + SLH-DSA-SHA2-128s (FIPS 205)
- Offline drand quicknet BLS12-381 beacon signature verification (pinned G2 pubkey)
- Offline Sigstore/Rekor RFC-6962 Merkle inclusion proof & anchor verification
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from vpp.canon import canonical_digest, canonical_json_bytes
from vpp.challenge import (
    CHALLENGE_RECEIPT_FORMAT_V02,
    DRAND_QUICKNET_CHAIN_HASH,
    derive_challenge_positions,
    sign_challenge_receipt,
    verify_challenge_receipt,
    verify_drand_quicknet_bls,
)
from vpp.merkle import MerkleSumTree, MerkleTree, encode_u64_le
from vpp.pq import (
    DEFAULT_SLH_DSA_ALGORITHM,
    MLDSA87Keypair,
    SLHDSAKeypair,
    slh_dsa_available,
)
from vpp.receipts import (
    CLAIM_CEILING,
    RECEIPT_FORMAT_V02,
    attach_pq_signatures,
    load_or_create_keypair,
    sign_receipt,
    verify_receipt,
)
from vpp.rekor import (
    receipt_anchor_sha256,
    rfc6962_leaf_hash,
    rfc6962_node_hash,
    verify_rekor_anchor,
    verify_rfc6962_inclusion_proof,
)
from vpp.scoring import ScoringSpecV02, aggregate_metrics


def _make_v02_unsigned() -> dict:
    leaves = [1_200_000, 800_000, 1_500_000, 900_000]
    total_bytes = 20
    metrics = aggregate_metrics(sum(leaves), len(leaves), total_bytes)
    spec = ScoringSpecV02().to_dict()
    mst = MerkleSumTree(leaves)
    mt = MerkleTree([encode_u64_le(v) for v in leaves])
    return {
        "receipt_format": RECEIPT_FORMAT_V02,
        "corpus_merkle_root": "a" * 64,
        "corpus_commitment": {"merkle_root": "a" * 64},
        "scoring_spec_hash": canonical_digest(spec),
        "scoring_spec": spec,
        "model": "test/v03-model",
        "model_revision": "main",
        "model_weights_sha256": "b" * 64,
        "tokenizer_hash": "c" * 64,
        "harness_version": "0.3.0-dev",
        "nll_merkle_root": mt.root_hex,
        "nll_sum_merkle_root": mst.root_hex,
        "total_positions": metrics.total_positions,
        "total_utf8_bytes": metrics.total_utf8_bytes,
        "total_nll_micro_nats": metrics.total_nll_micro_nats,
        "bits_per_byte_micro": metrics.bits_per_byte_micro,
        "mean_nll_per_token_micro_nats": metrics.mean_nll_per_token_micro_nats,
        "wall_clock_seconds": 1,
        "hardware": "test-cpu",
        "timestamp": "2026-01-01T00:00:00Z",
        "prev_receipt_digest": None,
        "claim_ceiling": CLAIM_CEILING,
        "caveats": [],
        "env_versions": {"python": "3.13", "torch": "2.6", "transformers": "4.50"},
    }


def test_triple_hybrid_ed25519_mldsa87_slh_dsa_sign_and_tamper(tmp_path: Path):
    assert slh_dsa_available(DEFAULT_SLH_DSA_ALGORITHM), "OpenSSL SLH-DSA-SHA2-128s required"

    ed_priv, ed_pub = load_or_create_keypair(tmp_path / "ed25519.pem")
    mldsa_kp = MLDSA87Keypair.load_or_create(tmp_path / "mldsa87.pem")
    slh_kp = SLHDSAKeypair.load_or_create(tmp_path / "slh_dsa.pem")

    # Reload from disk to verify persistence round-trip
    mldsa_kp2 = MLDSA87Keypair.load_or_create(tmp_path / "mldsa87.pem")
    slh_kp2 = SLHDSAKeypair.load_or_create(tmp_path / "slh_dsa.pem")
    assert mldsa_kp2.pubkey_hex == mldsa_kp.pubkey_hex
    assert slh_kp2.pubkey_hex == slh_kp.pubkey_hex

    receipt = sign_receipt(
        _make_v02_unsigned(),
        ed_priv,
        ed_pub,
        mldsa_keypair=mldsa_kp2,
        slh_dsa_keypair=slh_kp2,
    )
    ok, _ = verify_receipt(receipt)
    assert ok

    # Co-signing an existing Ed25519-only receipt preserves Ed25519 and passes all 3 checks
    ed_only = sign_receipt(_make_v02_unsigned(), ed_priv, ed_pub)
    upgraded = attach_pq_signatures(ed_only, mldsa_keypair=mldsa_kp2, slh_dsa_keypair=slh_kp2)
    assert upgraded.signature == ed_only.signature
    ok_up, _ = verify_receipt(upgraded)
    assert ok_up

    # Tamper ML-DSA-87 signature -> MUST FAIL
    d_bad_mldsa = receipt.to_dict()
    sig_hex = d_bad_mldsa["pq_signatures"]["mldsa87"]["signature_hex"]
    d_bad_mldsa["pq_signatures"]["mldsa87"]["signature_hex"] = ("ff" if sig_hex[:2] != "ff" else "00") + sig_hex[2:]
    ok_m, msg_m = verify_receipt(d_bad_mldsa)
    assert not ok_m and "ML-DSA-87" in msg_m

    # Tamper SLH-DSA signature -> MUST FAIL
    d_bad_slh = receipt.to_dict()
    s_hex = d_bad_slh["pq_signatures"]["slh_dsa"]["signature_hex"]
    d_bad_slh["pq_signatures"]["slh_dsa"]["signature_hex"] = ("ff" if s_hex[:2] != "ff" else "00") + s_hex[2:]
    ok_s, msg_s = verify_receipt(d_bad_slh)
    assert not ok_s and "SLH-DSA" in msg_s

    # Tamper payload field -> MUST FAIL
    d_bad_body = receipt.to_dict()
    d_bad_body["hardware"] = "forged-gpu"
    ok_b, _ = verify_receipt(d_bad_body)
    assert not ok_b


def test_offline_drand_quicknet_bls12_381_verification(tmp_path: Path):
    # Real drand quicknet round 1 (pinned historical test vector, verified offline against pinned G2 key)
    # Round 1 is immutable on quicknet: https://api.drand.sh/52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971/public/1
    round_num = 1
    sig_hex = "b55e7cb2d5c613ee0b2e28d6750aabbb78c39dcc96bd9d38c2c2e12198df95571de8e8e402a0cc48871c7089a2b3af4b"
    rand_hex = "1466a6cd24e327188770752f6134001c64d6efcc590ccc26b721611ad96f165a"

    ok, msg = verify_drand_quicknet_bls(round_num, sig_hex, rand_hex)
    assert ok, msg

    # Wrong round number -> MUST FAIL pairing check
    ok_r, _ = verify_drand_quicknet_bls(round_num + 1, sig_hex, rand_hex)
    assert not ok_r

    # Tampered randomness -> MUST FAIL SHA256(sig) == randomness check
    ok_rand, _ = verify_drand_quicknet_bls(round_num, sig_hex, "00" * 32)
    assert not ok_rand

    # Tampered signature -> MUST FAIL
    bad_sig = ("00" if sig_hex[:2] != "00" else "ff") + sig_hex[2:]
    ok_sig, _ = verify_drand_quicknet_bls(round_num, bad_sig, hashlib.sha256(bytes.fromhex(bad_sig)).hexdigest())
    assert not ok_sig

    # verify_challenge_receipt enforces offline BLS check on quicknet beacons
    ed_priv, ed_pub = load_or_create_keypair(tmp_path / "ch.pem")
    target_digest = "d" * 64
    nll_root = "e" * 64
    positions = derive_challenge_positions(rand_hex, target_digest, nll_root, 1000, 8)
    unsigned_ch = {
        "receipt_format": CHALLENGE_RECEIPT_FORMAT_V02,
        "target_receipt_digest": target_digest,
        "target_model": "test/model",
        "target_nll_merkle_root": nll_root,
        "target_total_positions": 1000,
        "target_receipt_timestamp": "2020-01-01T00:00:00Z",
        "drand_round": round_num,
        "drand_randomness": rand_hex,
        "drand_timestamp": "2023-08-23T15:09:27Z",
        "drand_endpoint": "https://api.drand.sh",
        "drand_signature": sig_hex,
        "drand_chain_hash": DRAND_QUICKNET_CHAIN_HASH,
        "num_challenges": 8,
        "derived_positions": positions,
        "position_results": [],
        "overall_pass": True,
        "timestamp": "2026-01-01T00:00:00Z",
        "prev_challenge_digest": None,
        "claim_ceiling": CLAIM_CEILING,
        "caveats": [],
    }
    ch_receipt = sign_challenge_receipt(unsigned_ch, ed_priv, ed_pub)
    ok_ch, _ = verify_challenge_receipt(ch_receipt, require_bls=True)
    assert ok_ch

    # Forge drand_round on challenge receipt -> MUST FAIL BLS check
    forged = dict(unsigned_ch)
    forged["drand_round"] = round_num + 1
    forged_ch = sign_challenge_receipt(forged, ed_priv, ed_pub)
    ok_f, msg_f = verify_challenge_receipt(forged_ch, require_bls=True)
    assert not ok_f and "BLS" in msg_f


def _build_rfc6962_tree(leaves: list[bytes]) -> tuple[bytes, list[list[bytes]]]:
    """Reference RFC-6962 tree builder for testing inclusion proofs across tree sizes."""
    def root_of(items: list[bytes]) -> bytes:
        n = len(items)
        if n == 1:
            return rfc6962_leaf_hash(items[0])
        k = 1 << ((n - 1).bit_length() - 1)
        return rfc6962_node_hash(root_of(items[:k]), root_of(items[k:]))

    def proof_of(idx: int, items: list[bytes]) -> list[bytes]:
        n = len(items)
        if n == 1:
            return []
        k = 1 << ((n - 1).bit_length() - 1)
        if idx < k:
            return proof_of(idx, items[:k]) + [root_of(items[k:])]
        return proof_of(idx - k, items[k:]) + [root_of(items[:k])]

    return root_of(leaves), [proof_of(i, leaves) for i in range(len(leaves))]


def test_rfc6962_inclusion_proof_and_rekor_anchor_offline(tmp_path: Path):
    # Exhaustively test RFC-6962 proof verification across tree sizes 1..12
    for size in range(1, 13):
        leaves = [f"leaf-{i}".encode() for i in range(size)]
        root, proofs = _build_rfc6962_tree(leaves)
        for idx in range(size):
            ok, msg = verify_rfc6962_inclusion_proof(
                rfc6962_leaf_hash(leaves[idx]),
                idx,
                size,
                [h.hex() for h in proofs[idx]],
                root.hex(),
            )
            assert ok, f"size={size} idx={idx}: {msg}"

    # Tampered root must fail
    leaves = [b"a", b"b", b"c", b"d", b"e"]
    root, proofs = _build_rfc6962_tree(leaves)
    ok_bad, _ = verify_rfc6962_inclusion_proof(
        rfc6962_leaf_hash(leaves[2]),
        2,
        5,
        [h.hex() for h in proofs[2]],
        ("00" * 32),
    )
    assert not ok_bad

    # End-to-end offline Rekor anchor attached to a signed VPPReceipt
    ed_priv, ed_pub = load_or_create_keypair(tmp_path / "ed.pem")
    receipt = sign_receipt(_make_v02_unsigned(), ed_priv, ed_pub)
    r_dict = receipt.to_dict()

    p256_sk = ec.generate_private_key(ec.SECP256R1())
    pub_pem = p256_sk.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    sig = p256_sk.sign(canonical_json_bytes(r_dict), ec.ECDSA(hashes.SHA256()))
    body_obj = {
        "apiVersion": "0.0.1",
        "kind": "hashedrekord",
        "spec": {
            "data": {"hash": {"algorithm": "sha256", "value": receipt_anchor_sha256(r_dict)}},
            "signature": {
                "content": base64.b64encode(sig).decode("ascii"),
                "publicKey": {"content": base64.b64encode(pub_pem).decode("ascii")},
            },
        },
    }
    body_bytes = json.dumps(body_obj, sort_keys=True).encode("utf-8")
    tree_leaves = [b"other-0", body_bytes, b"other-2"]
    tree_root, tree_proofs = _build_rfc6962_tree(tree_leaves)
    checkpoint = f"rekor.sigstore.dev - 123\n3\n{base64.b64encode(tree_root).decode('ascii')}\n"

    anchor = {
        "rekor_url": "https://rekor.sigstore.dev",
        "uuid": "test-uuid",
        "logIndex": 1,
        "logID": "0" * 64,
        "integratedTime": 1770000000,
        "body": base64.b64encode(body_bytes).decode("ascii"),
        "inclusionProof": {
            "logIndex": 1,
            "treeSize": 3,
            "rootHash": tree_root.hex(),
            "hashes": [h.hex() for h in tree_proofs[1]],
            "checkpoint": checkpoint,
        },
    }

    ok_a, msg_a = verify_rekor_anchor(r_dict, anchor)
    assert ok_a, msg_a

    # Attach to receipt and verify full VPPReceipt
    r_dict["rekor_anchor"] = anchor
    ok_full, _ = verify_receipt(r_dict)
    assert ok_full

    # Tamper receipt after anchoring -> MUST FAIL Rekor check (and Ed25519 check)
    r_tampered = dict(r_dict)
    r_tampered["hardware"] = "evil"
    ok_t, _ = verify_rekor_anchor(r_tampered, anchor)
    assert not ok_t
