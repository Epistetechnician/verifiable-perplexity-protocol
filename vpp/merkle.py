"""Domain-separated BLAKE3 binary Merkle tree with inclusion proofs.

Encoding rules:
- Leaf node:     BLAKE3(0x00 || leaf_bytes)
- Internal node: BLAKE3(0x01 || left_32 || right_32)
- Odd-width level: last node is duplicated (right = left)
- Empty tree:    BLAKE3(b"")
- Per-position NLL leaves: little-endian unsigned 64-bit integer (micro-nats)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Sequence

from .canon import blake3_bytes, blake3_hex

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"


def encode_u64_le(value: int) -> bytes:
    """Encode a non-negative integer as an 8-byte little-endian unsigned integer."""
    if value < 0 or value >= (1 << 64):
        raise ValueError(f"u64 value out of range: {value}")
    return struct.pack("<Q", value)


def hash_leaf(leaf_bytes: bytes) -> bytes:
    return blake3_bytes(LEAF_PREFIX + leaf_bytes)


def hash_node(left: bytes, right: bytes) -> bytes:
    return blake3_bytes(NODE_PREFIX + left + right)


@dataclass(frozen=True)
class MerkleProof:
    index: int
    total_leaves: int
    # Each entry is (side, hex_hash) where side is "L" (sibling on left) or "R" (sibling on right)
    siblings: list[tuple[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "total_leaves": self.total_leaves,
            "siblings": [[side, h] for side, h in self.siblings],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MerkleProof":
        return cls(
            index=int(d["index"]),
            total_leaves=int(d["total_leaves"]),
            siblings=[(str(s[0]), str(s[1])) for s in d["siblings"]],
        )


class MerkleTree:
    """Binary BLAKE3 Merkle tree supporting inclusion proof generation."""

    def __init__(self, leaves: Sequence[bytes]) -> None:
        self._total_leaves = len(leaves)
        self._levels: list[list[bytes]] = []
        if not leaves:
            self._root = blake3_bytes(b"")
            return

        current = [hash_leaf(leaf) for leaf in leaves]
        self._levels.append(current)
        while len(current) > 1:
            nxt: list[bytes] = []
            n = len(current)
            for i in range(0, n, 2):
                left = current[i]
                right = current[i + 1] if i + 1 < n else current[i]
                nxt.append(hash_node(left, right))
            self._levels.append(nxt)
            current = nxt
        self._root = current[0]

    @property
    def root(self) -> bytes:
        return self._root

    @property
    def root_hex(self) -> str:
        return self._root.hex()

    @property
    def total_leaves(self) -> int:
        return self._total_leaves

    def prove(self, index: int) -> MerkleProof:
        if index < 0 or index >= self._total_leaves:
            raise IndexError(f"Leaf index {index} out of range [0, {self._total_leaves})")
        siblings: list[tuple[str, str]] = []
        idx = index
        for level in self._levels[:-1]:
            if idx % 2 == 0:
                sib_idx = idx + 1 if idx + 1 < len(level) else idx
                siblings.append(("R", level[sib_idx].hex()))
            else:
                sib_idx = idx - 1
                siblings.append(("L", level[sib_idx].hex()))
            idx //= 2
        return MerkleProof(
            index=index,
            total_leaves=self._total_leaves,
            siblings=siblings,
        )

    @staticmethod
    def verify_proof(leaf_bytes: bytes, proof: MerkleProof, root_hex: str) -> bool:
        if proof.total_leaves <= 0 or proof.index < 0 or proof.index >= proof.total_leaves:
            return False
        cur = hash_leaf(leaf_bytes)
        idx = proof.index
        for side, sib_hex in proof.siblings:
            sib = bytes.fromhex(sib_hex)
            if side == "R":
                if idx % 2 != 0:
                    return False
                cur = hash_node(cur, sib)
            elif side == "L":
                if idx % 2 != 1:
                    return False
                cur = hash_node(sib, cur)
            else:
                return False
            idx //= 2
        return cur.hex() == root_hex


def merkle_root_from_u64s(values: Sequence[int]) -> tuple[str, MerkleTree]:
    """Build a Merkle tree over u64 little-endian leaves (e.g. micro-nat NLLs)."""
    leaves = [encode_u64_le(v) for v in values]
    tree = MerkleTree(leaves)
    return tree.root_hex, tree
