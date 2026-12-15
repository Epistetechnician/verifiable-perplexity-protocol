"""Full per-position NLL leaf retention (compressed u64-le binary + metadata)."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path
from typing import Any, Sequence

from .canon import blake3_hex

try:
    import zstandard as _zstd
except ImportError:  # pragma: no cover - fallback when zstandard is unavailable
    _zstd = None


def encode_leaves_bytes(values: Sequence[int]) -> bytes:
    """Pack a sequence of non-negative u64 micro-nat values as little-endian bytes."""
    n = len(values)
    if n == 0:
        return b""
    return struct.pack(f"<{n}Q", *values)


def decode_leaves_bytes(raw: bytes) -> list[int]:
    """Unpack concatenated little-endian u64 micro-nat bytes."""
    if len(raw) % 8 != 0:
        raise ValueError(f"Invalid leaves byte length {len(raw)}: must be a multiple of 8")
    n = len(raw) // 8
    if n == 0:
        return []
    return list(struct.unpack(f"<{n}Q", raw))


def save_nll_leaves(values: Sequence[int], output_dir: Path) -> tuple[Path, Path]:
    """Write compressed NLL leaves binary and `nll_leaves_meta.json` into `output_dir`.

    Uses zstandard (`nll_leaves.bin.zst`) when available, otherwise gzip (`nll_leaves.bin.gz`).
    Returns `(leaves_path, meta_path)`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = encode_leaves_bytes(values)
    raw_blake3 = blake3_hex(raw)

    if _zstd is not None:
        compression = "zstd"
        filename = "nll_leaves.bin.zst"
        compressed = _zstd.ZstdCompressor(level=3).compress(raw)
    else:  # pragma: no cover
        compression = "gzip"
        filename = "nll_leaves.bin.gz"
        compressed = gzip.compress(raw, compresslevel=6)

    leaves_path = output_dir / filename
    leaves_path.write_bytes(compressed)

    meta: dict[str, Any] = {
        "compression": compression,
        "encoding": "u64-le",
        "filename": filename,
        "leaf_count": len(values),
        "uncompressed_blake3": raw_blake3,
        "uncompressed_bytes": len(raw),
    }
    meta_path = output_dir / "nll_leaves_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return leaves_path, meta_path


def load_nll_leaves(leaves_path: Path, *, verify_meta: bool = True) -> list[int]:
    """Load and decompress NLL leaves from `.zst`, `.gz`, or raw binary.

    If `verify_meta` is True and a sibling `nll_leaves_meta.json` exists, verifies
    both `leaf_count` and `uncompressed_blake3`.
    """
    compressed = leaves_path.read_bytes()
    name = leaves_path.name.lower()
    if name.endswith(".zst"):
        if _zstd is None:
            raise RuntimeError("zstandard is required to decompress .zst leaf files")
        raw = _zstd.ZstdDecompressor().decompress(compressed)
    elif name.endswith(".gz"):
        raw = gzip.decompress(compressed)
    else:
        raw = compressed

    values = decode_leaves_bytes(raw)

    if verify_meta:
        meta_path = leaves_path.parent / "nll_leaves_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            expected_count = int(meta["leaf_count"])
            if len(values) != expected_count:
                raise ValueError(
                    f"Leaf count mismatch: decoded {len(values)}, metadata says {expected_count}"
                )
            expected_hash = str(meta["uncompressed_blake3"])
            actual_hash = blake3_hex(raw)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Leaves BLAKE3 mismatch: computed {actual_hash}, metadata says {expected_hash}"
                )

    return values
