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

from .canon import blake3_bytes

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"
SUM_NODE_PREFIX = b"\x02"
SUM_LEAF_PREFIX = b"\x03"


def encode_u64_le(value: int) -> bytes:
    """Encode a non-negative integer as an 8-byte little-endian unsigned integer."""
    if value < 0 or value >= (1 << 64):
        raise ValueError(f"u64 value out of range: {value}")
    return struct.pack("<Q", value)


def encode_u128_le(value: int) -> bytes:
    """Encode a non-negative integer as a 16-byte little-endian unsigned integer."""
    if value < 0 or value >= (1 << 128):
        raise ValueError(f"u128 value out of range: {value}")
    lo = value & ((1 << 64) - 1)
    hi = value >> 64
    return struct.pack("<QQ", lo, hi)


def hash_leaf(leaf_bytes: bytes) -> bytes:
    return blake3_bytes(LEAF_PREFIX + leaf_bytes)


def hash_node(left: bytes, right: bytes) -> bytes:
    return blake3_bytes(NODE_PREFIX + left + right)


def hash_sum_leaf(value: int) -> bytes:
    return blake3_bytes(SUM_LEAF_PREFIX + encode_u64_le(value))


def hash_sum_node(left_hash: bytes, right_hash: bytes, total_sum: int, total_count: int) -> bytes:
    return blake3_bytes(
        SUM_NODE_PREFIX
        + left_hash
        + right_hash
        + encode_u128_le(total_sum)
        + encode_u64_le(total_count)
    )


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


@dataclass(frozen=True)
class MerkleSumProof:
    """Inclusion + global-sum binding proof for a MerkleSumTree leaf."""

    index: int
    total_leaves: int
    # Each entry is (side, hex_hash, subtree_sum, subtree_count)
    siblings: list[tuple[str, str, int, int]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "total_leaves": self.total_leaves,
            "siblings": [[side, h, s, c] for side, h, s, c in self.siblings],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MerkleSumProof":
        return cls(
            index=int(d["index"]),
            total_leaves=int(d["total_leaves"]),
            siblings=[(str(x[0]), str(x[1]), int(x[2]), int(x[3])) for x in d["siblings"]],
        )


class MerkleSumTree:
    """Domain-separated BLAKE3 Merkle Sum Tree over non-negative u64 micro-nat leaves.

    Closes the v0.1 sum-check hole: every internal node commits to
        BLAKE3(0x02 || left_hash || right_hash || u128_le(sum) || u64_le(count))
    with odd trailing nodes promoted unchanged (never duplicated) so that
    `root_sum == sum(values)` and `root_count == len(values)` hold exactly.
    """

    def __init__(self, values: Sequence[int]) -> None:
        self._total_leaves = len(values)
        self._levels: list[list[tuple[bytes, int, int]]] = []
        if not values:
            self._root = blake3_bytes(SUM_NODE_PREFIX)
            self._total_sum = 0
            return

        current: list[tuple[bytes, int, int]] = []
        for v in values:
            if v < 0 or v >= (1 << 64):
                raise ValueError(f"MerkleSumTree leaf out of u64 range: {v}")
            current.append((hash_sum_leaf(v), v, 1))
        self._levels.append(current)

        while len(current) > 1:
            nxt: list[tuple[bytes, int, int]] = []
            n = len(current)
            for i in range(0, n, 2):
                if i + 1 < n:
                    lh, ls, lc = current[i]
                    rh, rs, rc = current[i + 1]
                    s = ls + rs
                    c = lc + rc
                    nxt.append((hash_sum_node(lh, rh, s, c), s, c))
                else:
                    # Odd trailing node: promote unchanged so sum & count are never doubled
                    nxt.append(current[i])
            self._levels.append(nxt)
            current = nxt

        self._root, self._total_sum, _ = current[0]

    @property
    def root(self) -> bytes:
        return self._root

    @property
    def root_hex(self) -> str:
        return self._root.hex()

    @property
    def total_sum(self) -> int:
        return self._total_sum

    @property
    def total_leaves(self) -> int:
        return self._total_leaves

    def prove(self, index: int) -> MerkleSumProof:
        if index < 0 or index >= self._total_leaves:
            raise IndexError(f"Leaf index {index} out of range [0, {self._total_leaves})")
        siblings: list[tuple[str, str, int, int]] = []
        idx = index
        for level in self._levels[:-1]:
            if idx % 2 == 0:
                if idx + 1 < len(level):
                    sh, ss, sc = level[idx + 1]
                    siblings.append(("R", sh.hex(), ss, sc))
            else:
                sh, ss, sc = level[idx - 1]
                siblings.append(("L", sh.hex(), ss, sc))
            idx //= 2
        return MerkleSumProof(
            index=index,
            total_leaves=self._total_leaves,
            siblings=siblings,
        )

    @staticmethod
    def verify_proof(
        leaf_value: int,
        proof: MerkleSumProof,
        root_hex: str,
        expected_total_sum: int,
        expected_total_count: int,
    ) -> bool:
        if leaf_value < 0 or leaf_value >= (1 << 64):
            return False
        if (
            proof.total_leaves <= 0
            or proof.total_leaves != expected_total_count
            or proof.index < 0
            or proof.index >= proof.total_leaves
        ):
            return False

        cur_h = hash_sum_leaf(leaf_value)
        cur_s = leaf_value
        cur_c = 1
        idx = proof.index
        level_size = proof.total_leaves
        step = 0

        while level_size > 1:
            if idx % 2 == 0 and idx + 1 == level_size:
                # Odd trailing node was promoted unchanged
                pass
            else:
                if step >= len(proof.siblings):
                    return False
                side, sib_hex, sib_s, sib_c = proof.siblings[step]
                step += 1
                if sib_s < 0 or sib_c <= 0:
                    return False
                try:
                    sib_h = bytes.fromhex(sib_hex)
                except ValueError:
                    return False
                expected_side = "R" if idx % 2 == 0 else "L"
                if side != expected_side:
                    return False
                cur_s += sib_s
                cur_c += sib_c
                if side == "R":
                    cur_h = hash_sum_node(cur_h, sib_h, cur_s, cur_c)
                else:
                    cur_h = hash_sum_node(sib_h, cur_h, cur_s, cur_c)
            idx //= 2
            level_size = (level_size + 1) // 2

        if step != len(proof.siblings):
            return False
        return (
            cur_h.hex() == root_hex
            and cur_s == expected_total_sum
            and cur_c == expected_total_count
        )
