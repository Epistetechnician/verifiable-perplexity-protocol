"""Canonical JSON serialization and BLAKE3 digest helpers for VPP.

Canonical JSON rules:
- UTF-8 encoded
- Recursively sorted object keys
- No insignificant whitespace (separators=(",", ":"))
- No IEEE-754 floats permitted (all measurements use fixed-point integers)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import blake3


def _assert_no_floats(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        raise TypeError(f"Floats are forbidden in canonical VPP JSON (at {path}: {obj!r})")
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Object keys must be strings (at {path}: {k!r})")
            _assert_no_floats(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_floats(v, f"{path}[{i}]")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` to canonical UTF-8 JSON bytes (sorted keys, compact, no floats)."""
    _assert_no_floats(obj)
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def blake3_bytes(data: bytes) -> bytes:
    """Return 32-byte BLAKE3 digest."""
    return blake3.blake3(data).digest()


def blake3_hex(data: bytes) -> str:
    """Return 64-char lowercase hex BLAKE3 digest."""
    return blake3.blake3(data).hexdigest()


def canonical_digest(obj: Any) -> str:
    """Return BLAKE3 hex digest of canonical JSON encoding of `obj`."""
    return blake3_hex(canonical_json_bytes(obj))


def package_content_hash(pkg_dir: Path | None = None) -> str:
    """Compute a deterministic BLAKE3 hash over all .py files in the vpp package."""
    root = pkg_dir if pkg_dir is not None else Path(__file__).resolve().parent
    hasher = blake3.blake3()
    for py_file in sorted(root.rglob("*.py")):
        rel = py_file.relative_to(root).as_posix().encode("utf-8")
        hasher.update(rel)
        hasher.update(b"\x00")
        hasher.update(py_file.read_bytes())
        hasher.update(b"\x00")
    return hasher.hexdigest()
