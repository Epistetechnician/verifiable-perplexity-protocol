"""Unit tests for BLAKE3 Merkle tree and inclusion proofs."""

import blake3
import pytest

from vpp.merkle import (
    LEAF_PREFIX,
    NODE_PREFIX,
    MerkleProof,
    MerkleTree,
    encode_u64_le,
    merkle_root_from_u64s,
)


def _b3(data: bytes) -> bytes:
    return blake3.blake3(data).digest()


def test_empty_tree():
    tree = MerkleTree([])
    assert tree.root_hex == blake3.blake3(b"").hexdigest()
    assert tree.total_leaves == 0
    with pytest.raises(IndexError):
        tree.prove(0)


def test_single_leaf_known_vector():
    leaf = encode_u64_le(1_234_567)
    tree = MerkleTree([leaf])
    expected = _b3(LEAF_PREFIX + leaf).hex()
    assert tree.root_hex == expected
    proof = tree.prove(0)
    assert proof.siblings == []
    assert MerkleTree.verify_proof(leaf, proof, tree.root_hex)


def test_three_leaves_odd_duplication_known_vector():
    leaves = [b"alpha", b"beta", b"gamma"]
    h0 = _b3(LEAF_PREFIX + b"alpha")
    h1 = _b3(LEAF_PREFIX + b"beta")
    h2 = _b3(LEAF_PREFIX + b"gamma")
    n01 = _b3(NODE_PREFIX + h0 + h1)
    n22 = _b3(NODE_PREFIX + h2 + h2)
    expected_root = _b3(NODE_PREFIX + n01 + n22).hex()

    tree = MerkleTree(leaves)
    assert tree.root_hex == expected_root

    for i, leaf in enumerate(leaves):
        proof = tree.prove(i)
        assert MerkleTree.verify_proof(leaf, proof, expected_root)
        # Tampered leaf must fail
        assert not MerkleTree.verify_proof(leaf + b"x", proof, expected_root)


def test_u64_merkle_proof_serialization_roundtrip():
    values = [0, 42, 1_000_000, 3_141_592, 9_999_999, 123_456, 7]
    root_hex, tree = merkle_root_from_u64s(values)
    for i, v in enumerate(values):
        proof = tree.prove(i)
        restored = MerkleProof.from_dict(proof.to_dict())
        assert MerkleTree.verify_proof(encode_u64_le(v), restored, root_hex)
        assert not MerkleTree.verify_proof(encode_u64_le(v + 1), restored, root_hex)
