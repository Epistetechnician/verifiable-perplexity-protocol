"""Beacon-derived commit-challenge verification round for VPP T1.

Implements RFC-008 §5 Phase 3 (Challenge):
1. Fetches public randomness from drand (no silent fallback to local randomness).
2. Enforces strict temporal ordering: beacon round timestamp MUST post-date
   the target receipt's `timestamp` (commitment before challenge).
3. Deterministically derives `num_challenges` (default 64) distinct positions
   in `[0, total_positions)` via:
     seed = BLAKE3(drand_randomness_bytes || receipt_digest_bytes || nll_merkle_root_bytes)
     stream = SHAKE256(seed)
     rejection sampling of 8-byte little-endian u64s without replacement.
4. Generates and verifies Merkle inclusion proofs for each challenged position
   against `nll_merkle_root` using the retained NLL leaves file.
5. Emits a signed, hash-chained `ChallengeReceipt` (on a separate chain head).
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .canon import blake3_bytes, blake3_hex, canonical_digest, canonical_json_bytes
from .leaves import load_nll_leaves
from .merkle import MerkleTree, encode_u64_le
from .receipts import (
    CLAIM_CEILING,
    load_or_create_keypair,
    read_chain_head,
    utc_now_iso,
    verify_receipt,
    write_chain_head,
)

CHALLENGE_RECEIPT_FORMAT = "vpp-challenge-0.1"
DEFAULT_NUM_CHALLENGES = 64

DRAND_ENDPOINTS: tuple[str, ...] = (
    "https://api.drand.sh",
    "https://drand.cloudflare.com",
)

# drand mainnet (default) parameters: round 1 emitted at genesis_time, period = 30s
DRAND_MAINNET_GENESIS = 1595431050
DRAND_MAINNET_PERIOD = 30


class DrandFetchError(RuntimeError):
    """Raised when drand public randomness cannot be fetched."""


class OrderingViolationError(ValueError):
    """Raised when a challenge beacon round does not post-date the receipt commitment."""


@dataclass(frozen=True)
class DrandBeacon:
    round: int
    randomness: str  # 64-char lowercase hex (32 bytes)
    timestamp_unix: int
    endpoint: str

    @property
    def timestamp_iso(self) -> str:
        return datetime.fromtimestamp(self.timestamp_unix, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )


def _http_get_json(url: str, *, timeout: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "abzu-vpp/0.1"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def drand_round_timestamp(
    round_num: int,
    *,
    genesis_time: int = DRAND_MAINNET_GENESIS,
    period: int = DRAND_MAINNET_PERIOD,
) -> int:
    """Compute the Unix timestamp (seconds) for a drand round (round 1 = genesis_time)."""
    if round_num < 1:
        raise ValueError(f"drand round must be >= 1, got {round_num}")
    return genesis_time + (round_num - 1) * period


def fetch_drand_info(
    endpoints: Sequence[str] = DRAND_ENDPOINTS,
    *,
    timeout: float = 10.0,
) -> tuple[int, int]:
    """Fetch (genesis_time, period) from drand `/info`, falling back to mainnet constants."""
    for base in endpoints:
        try:
            data = _http_get_json(f"{base.rstrip('/')}/info", timeout=timeout)
            return int(data["genesis_time"]), int(data["period"])
        except Exception:
            continue
    return DRAND_MAINNET_GENESIS, DRAND_MAINNET_PERIOD


def fetch_drand_round(
    round_num: int | None = None,
    *,
    endpoints: Sequence[str] = DRAND_ENDPOINTS,
    timeout: float = 10.0,
    genesis_time: int | None = None,
    period: int | None = None,
) -> DrandBeacon:
    """Fetch a drand round (or latest if round_num is None).

    Raises `DrandFetchError` if all endpoints fail. Never falls back to local randomness.
    """
    if genesis_time is None or period is None:
        genesis_time, period = fetch_drand_info(endpoints, timeout=timeout)

    path = "/public/latest" if round_num is None else f"/public/{round_num}"
    errors: list[str] = []
    for base in endpoints:
        url = f"{base.rstrip('/')}{path}"
        try:
            data = _http_get_json(url, timeout=timeout)
            r = int(data["round"])
            rand_hex = str(data["randomness"]).lower()
            if len(rand_hex) != 64:
                raise ValueError(f"Unexpected randomness length: {len(rand_hex)}")
            bytes.fromhex(rand_hex)  # validate hex
            ts = drand_round_timestamp(r, genesis_time=genesis_time, period=period)
            return DrandBeacon(round=r, randomness=rand_hex, timestamp_unix=ts, endpoint=base)
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    raise DrandFetchError(
        "Failed to fetch drand beacon randomness from all endpoints (refusing local fallback): "
        + "; ".join(errors)
    )


def wait_for_drand_round(
    target_round: int,
    *,
    endpoints: Sequence[str] = DRAND_ENDPOINTS,
    poll_interval: float = 5.0,
    max_wait_seconds: float = 600.0,
    timeout: float = 10.0,
) -> DrandBeacon:
    """Poll drand endpoints until `target_round` is published or `max_wait_seconds` elapses."""
    genesis_time, period = fetch_drand_info(endpoints, timeout=timeout)
    target_ts = drand_round_timestamp(target_round, genesis_time=genesis_time, period=period)
    deadline = time.monotonic() + max_wait_seconds

    while True:
        now_unix = time.time()
        if now_unix < target_ts:
            sleep_for = min(poll_interval, max(0.5, target_ts - now_unix + 1.0))
            if time.monotonic() + sleep_for > deadline:
                raise DrandFetchError(
                    f"Timed out waiting for drand round {target_round} (target_ts={target_ts})"
                )
            time.sleep(sleep_for)
            continue

        try:
            return fetch_drand_round(
                target_round,
                endpoints=endpoints,
                timeout=timeout,
                genesis_time=genesis_time,
                period=period,
            )
        except DrandFetchError:
            if time.monotonic() >= deadline:
                raise DrandFetchError(
                    f"Timed out polling for drand round {target_round} after {max_wait_seconds:.0f}s"
                )
            time.sleep(poll_interval)


def parse_iso_utc(ts: str) -> int:
    """Parse an ISO-8601 UTC timestamp string into Unix epoch seconds."""
    norm = ts.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def check_beacon_ordering(receipt_timestamp_iso: str, beacon_timestamp_unix: int) -> None:
    """Verify that the drand beacon round strictly post-dates the receipt timestamp."""
    receipt_unix = parse_iso_utc(receipt_timestamp_iso)
    if beacon_timestamp_unix <= receipt_unix:
        beacon_iso = datetime.fromtimestamp(beacon_timestamp_unix, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        raise OrderingViolationError(
            f"Ordering violation: beacon round timestamp ({beacon_iso}, unix={beacon_timestamp_unix}) "
            f"does not post-date receipt timestamp ({receipt_timestamp_iso}, unix={receipt_unix}). "
            "Commitment must precede challenge."
        )


def derive_challenge_positions(
    drand_randomness_hex: str,
    receipt_digest_hex: str,
    nll_merkle_root_hex: str,
    total_positions: int,
    num_challenges: int = DEFAULT_NUM_CHALLENGES,
) -> list[int]:
    """Deterministically derive `num_challenges` distinct positions in `[0, total_positions)`.

    Derivation:
      seed = BLAKE3(drand_randomness_bytes || receipt_digest_bytes || nll_merkle_root_bytes)
      stream = SHAKE256(seed)
      Read 8-byte little-endian unsigned integers `v` sequentially.
      Reject if `v >= (2^64 - (2^64 % total_positions))` (unbiased rejection sampling).
      Compute `pos = v % total_positions`; reject if `pos` was already selected.
      Stop once `min(num_challenges, total_positions)` distinct positions are collected.
    """
    if total_positions <= 0:
        raise ValueError(f"total_positions must be > 0, got {total_positions}")
    if num_challenges <= 0:
        raise ValueError(f"num_challenges must be > 0, got {num_challenges}")

    target = min(num_challenges, total_positions)
    seed_input = (
        bytes.fromhex(drand_randomness_hex)
        + bytes.fromhex(receipt_digest_hex)
        + bytes.fromhex(nll_merkle_root_hex)
    )
    seed = blake3_bytes(seed_input)

    u64_space = 1 << 64
    limit = u64_space - (u64_space % total_positions)

    positions: list[int] = []
    seen: set[int] = set()
    xof = hashlib.shake_256(seed)

    # Squeeze in growing buffers (SHAKE256 is deterministic prefix-consistent)
    buf_len = max(1024, target * 16)
    offset = 0
    buf = xof.digest(buf_len)

    while len(positions) < target:
        if offset + 8 > len(buf):
            buf_len *= 2
            buf = xof.digest(buf_len)
        (v,) = struct.unpack_from("<Q", buf, offset)
        offset += 8
        if v >= limit:
            continue
        pos = v % total_positions
        if pos in seen:
            continue
        seen.add(pos)
        positions.append(pos)

    return positions


@dataclass(frozen=True)
class ChallengeReceipt:
    receipt_format: str
    target_receipt_digest: str
    target_model: str
    target_nll_merkle_root: str
    target_total_positions: int
    target_receipt_timestamp: str
    drand_round: int
    drand_randomness: str
    drand_timestamp: str
    num_challenges: int
    derived_positions: list[int]
    position_results: list[dict[str, Any]]
    overall_pass: bool
    timestamp: str
    prev_challenge_digest: str | None
    signature: str
    pubkey_hex: str
    claim_ceiling: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return canonical_digest(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ChallengeReceipt":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def sign_challenge_receipt(
    unsigned_fields: dict[str, Any],
    private_key: Ed25519PrivateKey,
    pubkey_hex: str,
) -> ChallengeReceipt:
    payload = dict(unsigned_fields)
    payload["pubkey_hex"] = pubkey_hex
    payload.pop("signature", None)
    msg = canonical_json_bytes(payload)
    payload["signature"] = private_key.sign(msg).hex()
    return ChallengeReceipt.from_dict(payload)


def verify_challenge_receipt(
    receipt: ChallengeReceipt | dict[str, Any],
    *,
    expected_prev_digest: str | None = None,
    check_prev_digest: bool = False,
) -> tuple[bool, str]:
    d = receipt.to_dict() if isinstance(receipt, ChallengeReceipt) else dict(receipt)

    if d.get("receipt_format") != CHALLENGE_RECEIPT_FORMAT:
        return False, f"Unsupported receipt_format: {d.get('receipt_format')}"

    if check_prev_digest and d.get("prev_challenge_digest") != expected_prev_digest:
        return (
            False,
            f"prev_challenge_digest mismatch: got {d.get('prev_challenge_digest')}, expected {expected_prev_digest}",
        )

    # Re-verify position derivation determinism
    try:
        recomputed = derive_challenge_positions(
            d["drand_randomness"],
            d["target_receipt_digest"],
            d["target_nll_merkle_root"],
            int(d["target_total_positions"]),
            int(d["num_challenges"]),
        )
    except Exception as exc:
        return False, f"Position derivation check failed: {exc}"

    if recomputed != d.get("derived_positions"):
        return False, "derived_positions does not match deterministic SHAKE256 derivation"

    sig_hex = d.get("signature", "")
    pub_hex = d.get("pubkey_hex", "")
    try:
        sig_bytes = bytes.fromhex(sig_hex)
        pub_bytes = bytes.fromhex(pub_hex)
        pub_key = Ed25519PublicKey.from_public_bytes(pub_bytes)
        unsigned = {k: v for k, v in d.items() if k != "signature"}
        pub_key.verify(sig_bytes, canonical_json_bytes(unsigned))
    except (ValueError, TypeError, InvalidSignature) as exc:
        return False, f"Signature verification failed: {exc}"

    return True, blake3_hex(canonical_json_bytes(d))


def execute_challenge(
    receipt_path: Path,
    leaves_path: Path,
    beacon: DrandBeacon,
    *,
    key_path: Path,
    chain_head_path: Path | None = None,
    output_path: Path | None = None,
    num_challenges: int = DEFAULT_NUM_CHALLENGES,
) -> tuple[ChallengeReceipt, str]:
    """Execute a full commit-challenge verification round and emit a signed ChallengeReceipt."""
    receipt_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
    ok, target_digest = verify_receipt(receipt_dict)
    if not ok:
        raise ValueError(f"Target receipt failed verification: {target_digest}")

    # Enforce strict commit-before-challenge ordering
    check_beacon_ordering(receipt_dict["timestamp"], beacon.timestamp_unix)

    leaves_u64 = load_nll_leaves(leaves_path, verify_meta=True)
    total_positions = int(receipt_dict["total_positions"])
    if len(leaves_u64) != total_positions:
        raise ValueError(
            f"Leaves count ({len(leaves_u64)}) does not match receipt total_positions ({total_positions})"
        )

    nll_merkle_root = str(receipt_dict["nll_merkle_root"])
    positions = derive_challenge_positions(
        beacon.randomness,
        target_digest,
        nll_merkle_root,
        total_positions,
        num_challenges=num_challenges,
    )

    tree = MerkleTree([encode_u64_le(v) for v in leaves_u64])
    position_results: list[dict[str, Any]] = []
    all_verified = True
    for pos in positions:
        val = leaves_u64[pos]
        proof = tree.prove(pos)
        verified = MerkleTree.verify_proof(encode_u64_le(val), proof, nll_merkle_root)
        if not verified:
            all_verified = False
        position_results.append(
            {
                "nll_micro_nats": val,
                "position": pos,
                "verified": verified,
            }
        )

    overall_pass = all_verified and (tree.root_hex == nll_merkle_root)

    priv_key, pubkey_hex = load_or_create_keypair(key_path)
    prev_digest = read_chain_head(chain_head_path) if chain_head_path else None

    unsigned_fields: dict[str, Any] = {
        "claim_ceiling": CLAIM_CEILING,
        "derived_positions": positions,
        "drand_randomness": beacon.randomness,
        "drand_round": beacon.round,
        "drand_timestamp": beacon.timestamp_iso,
        "num_challenges": len(positions),
        "overall_pass": overall_pass,
        "position_results": position_results,
        "prev_challenge_digest": prev_digest,
        "receipt_format": CHALLENGE_RECEIPT_FORMAT,
        "target_model": receipt_dict["model"],
        "target_nll_merkle_root": nll_merkle_root,
        "target_receipt_digest": target_digest,
        "target_receipt_timestamp": receipt_dict["timestamp"],
        "target_total_positions": total_positions,
        "timestamp": utc_now_iso(),
    }

    challenge_receipt = sign_challenge_receipt(unsigned_fields, priv_key, pubkey_hex)
    challenge_digest = challenge_receipt.digest()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                challenge_receipt.to_dict(),
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    if chain_head_path is not None:
        write_chain_head(chain_head_path, challenge_digest)

    return challenge_receipt, challenge_digest
