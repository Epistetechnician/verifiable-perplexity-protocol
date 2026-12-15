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
from .corpus import load_corpus_snapshot_with_domains
from .eprocess import (
    DEFAULT_ALPHA_PPM,
    DEFAULT_HW_TOLERANCE_MICRO_NATS,
    adjudicate_spot_check,
)
from .leaves import load_nll_leaves
from .merkle import MerkleSumTree, MerkleTree, encode_u64_le
from .receipts import (
    CLAIM_CEILING,
    RECEIPT_FORMAT_V02,
    load_or_create_keypair,
    read_chain_head,
    utc_now_iso,
    verify_receipt,
    write_chain_head,
)
from .scoring import (
    ScoringSpecV02,
    compute_window_nlls_micro_nats,
    document_passes_filter,
    parse_scoring_spec,
    split_document_windows,
)

CHALLENGE_RECEIPT_FORMAT = "vpp-challenge-0.1"
CHALLENGE_RECEIPT_FORMAT_V02 = "vpp-challenge-0.2"
SPOTCHECK_RECEIPT_FORMAT = "vpp-spotcheck-0.2"
DEFAULT_NUM_CHALLENGES = 64

DRAND_ENDPOINTS: tuple[str, ...] = (
    "https://api.drand.sh",
    "https://drand.cloudflare.com",
)

# drand mainnet (default) parameters: round 1 emitted at genesis_time, period = 30s
DRAND_MAINNET_GENESIS = 1595431050
DRAND_MAINNET_PERIOD = 30

# drand quicknet (unchained, 3s period, BLS12-381 G1 signatures, RFC-9380)
DRAND_QUICKNET_CHAIN_HASH = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
DRAND_QUICKNET_GENESIS = 1692803367
DRAND_QUICKNET_PERIOD = 3
DRAND_QUICKNET_PUBKEY_HEX = (
    "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8"
    "c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb5"
    "ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a"
)
DRAND_QUICKNET_DST = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"


def verify_drand_quicknet_bls(
    round_num: int,
    signature_hex: str,
    randomness_hex: str,
    *,
    pubkey_hex: str = DRAND_QUICKNET_PUBKEY_HEX,
) -> tuple[bool, str]:
    """Offline BLS12-381 threshold signature verification for drand quicknet (bls-unchained-g1-rfc9380).

    Verifies:
      1. SHA-256(signature) == randomness
      2. Subgroup membership of pk_G2 and sig_G1
      3. Pairing equation e(sig_G1, -G2) * e(H_G1(SHA256(u64_be(round))), pk_G2) == 1
    """
    try:
        from py_ecc.bls.g2_primitives import pubkey_to_G1, signature_to_G2, subgroup_check
        from py_ecc.bls.hash_to_curve import hash_to_G1
        from py_ecc.optimized_bls12_381 import FQ12, G2, neg, pairing
    except ImportError as exc:
        return False, f"py_ecc not installed for offline BLS12-381 verification: {exc}"

    try:
        sig_bytes = bytes.fromhex(signature_hex)
        pk_bytes = bytes.fromhex(pubkey_hex)
    except ValueError as exc:
        return False, f"Malformed hex in drand BLS inputs: {exc}"

    if len(sig_bytes) != 48:
        return False, f"Expected 48-byte G1 signature, got {len(sig_bytes)} bytes"
    if len(pk_bytes) != 96:
        return False, f"Expected 96-byte G2 public key, got {len(pk_bytes)} bytes"

    computed_rand = hashlib.sha256(sig_bytes).hexdigest()
    if computed_rand != randomness_hex.lower():
        return (
            False,
            f"drand randomness ({randomness_hex}) != SHA256(signature) ({computed_rand})",
        )

    try:
        pk_G2 = signature_to_G2(pk_bytes)
        sig_G1 = pubkey_to_G1(sig_bytes)
    except Exception as exc:
        return False, f"BLS12-381 point decompression failed: {exc}"

    if not subgroup_check(pk_G2) or not subgroup_check(sig_G1):
        return False, "BLS12-381 subgroup check failed"

    msg = hashlib.sha256(struct.pack(">Q", int(round_num))).digest()
    h_G1 = hash_to_G1(msg, DRAND_QUICKNET_DST, hashlib.sha256)

    if (pairing(neg(G2), sig_G1) * pairing(pk_G2, h_G1)) != FQ12.one():
        return False, f"drand quicknet BLS12-381 pairing check failed for round {round_num}"
    return True, f"Verified drand quicknet BLS12-381 round {round_num}"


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
    signature: str = ""  # BLS12-381 threshold signature hex when returned by drand
    chain_hash: str = ""  # drand chain hash (e.g. quicknet or mainnet)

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
    chain: str = "mainnet",
    verify_bls: bool = True,
) -> DrandBeacon:
    """Fetch a drand round (or latest if round_num is None).

    Supports `chain="quicknet"` (3s period, offline BLS12-381 verified) and `chain="mainnet"` (30s).
    Raises `DrandFetchError` if all endpoints fail. Never falls back to local randomness.
    """
    is_quicknet = chain == "quicknet" or chain == DRAND_QUICKNET_CHAIN_HASH
    chain_prefix = f"/{DRAND_QUICKNET_CHAIN_HASH}" if is_quicknet else ""
    chain_hash = DRAND_QUICKNET_CHAIN_HASH if is_quicknet else ""

    if genesis_time is None or period is None:
        if is_quicknet:
            genesis_time, period = DRAND_QUICKNET_GENESIS, DRAND_QUICKNET_PERIOD
        else:
            genesis_time, period = fetch_drand_info(endpoints, timeout=timeout)

    path = f"{chain_prefix}/public/latest" if round_num is None else f"{chain_prefix}/public/{round_num}"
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
            sig_hex = str(data.get("signature", "")).lower()
            if is_quicknet and verify_bls:
                bls_ok, bls_msg = verify_drand_quicknet_bls(r, sig_hex, rand_hex)
                if not bls_ok:
                    raise ValueError(f"Offline BLS12-381 verification failed: {bls_msg}")
            return DrandBeacon(
                round=r,
                randomness=rand_hex,
                timestamp_unix=ts,
                endpoint=base,
                signature=sig_hex,
                chain_hash=chain_hash,
            )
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
    chain: str = "mainnet",
) -> DrandBeacon:
    """Poll drand endpoints until `target_round` is published or `max_wait_seconds` elapses."""
    is_quicknet = chain == "quicknet" or chain == DRAND_QUICKNET_CHAIN_HASH
    if is_quicknet:
        genesis_time, period = DRAND_QUICKNET_GENESIS, DRAND_QUICKNET_PERIOD
        poll_interval = min(poll_interval, 2.0)
    else:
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
                chain=chain,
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
    drand_signature: str | None = None
    drand_chain_hash: str | None = None
    drand_endpoint: str | None = None
    caveats: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for opt in ("drand_signature", "drand_chain_hash", "drand_endpoint", "caveats"):
            if d[opt] is None:
                del d[opt]
        return d

    def digest(self) -> str:
        return canonical_digest(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ChallengeReceipt":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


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
    require_pass: bool = True,
    require_bls: bool = False,
) -> tuple[bool, str]:
    d = receipt.to_dict() if isinstance(receipt, ChallengeReceipt) else dict(receipt)

    fmt = d.get("receipt_format")
    if fmt not in (CHALLENGE_RECEIPT_FORMAT, CHALLENGE_RECEIPT_FORMAT_V02, SPOTCHECK_RECEIPT_FORMAT):
        return False, f"Unsupported receipt_format: {fmt}"

    if check_prev_digest and d.get("prev_challenge_digest") != expected_prev_digest:
        return (
            False,
            f"prev_challenge_digest mismatch: got {d.get('prev_challenge_digest')}, expected {expected_prev_digest}",
        )

    # Enforce strict commit-before-challenge temporal ordering
    try:
        beacon_unix = parse_iso_utc(str(d["drand_timestamp"]))
        check_beacon_ordering(str(d["target_receipt_timestamp"]), beacon_unix)
    except Exception as exc:
        return False, f"Beacon ordering check failed: {exc}"

    # Offline BLS12-381 verification for drand quicknet beacons
    chain_hash = str(d.get("drand_chain_hash") or "")
    drand_sig = str(d.get("drand_signature") or "")
    if chain_hash == DRAND_QUICKNET_CHAIN_HASH and drand_sig:
        bls_ok, bls_msg = verify_drand_quicknet_bls(
            int(d["drand_round"]),
            drand_sig,
            str(d["drand_randomness"]),
        )
        if not bls_ok:
            return False, f"drand quicknet BLS verification failed: {bls_msg}"
    elif require_bls:
        return False, "require_bls=True but receipt does not contain a drand quicknet BLS signature"

    if require_pass and not bool(d.get("overall_pass")):
        return False, "Challenge receipt overall_pass is False"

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
    is_v02 = receipt_dict.get("receipt_format") == RECEIPT_FORMAT_V02
    sum_tree = MerkleSumTree(leaves_u64) if is_v02 else None
    expected_sum_root = str(receipt_dict.get("nll_sum_merkle_root", ""))
    expected_total_nll = int(receipt_dict["total_nll_micro_nats"])

    position_results: list[dict[str, Any]] = []
    all_verified = True
    for pos in positions:
        val = leaves_u64[pos]
        proof = tree.prove(pos)
        verified = MerkleTree.verify_proof(encode_u64_le(val), proof, nll_merkle_root)
        if is_v02 and sum_tree is not None:
            sproof = sum_tree.prove(pos)
            sum_ok = MerkleSumTree.verify_proof(
                val, sproof, expected_sum_root, expected_total_nll, total_positions
            )
            verified = verified and sum_ok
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
    if is_v02 and sum_tree is not None:
        overall_pass = (
            overall_pass
            and (sum_tree.root_hex == expected_sum_root)
            and (sum_tree.total_sum == expected_total_nll)
        )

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


def execute_spot_check(
    receipt_path: Path,
    corpus_dir: Path,
    leaves_path: Path,
    beacon: DrandBeacon,
    *,
    key_path: Path,
    chain_head_path: Path | None = None,
    output_path: Path | None = None,
    num_challenges: int = DEFAULT_NUM_CHALLENGES,
    device: str | None = None,
    alpha_ppm: int = DEFAULT_ALPHA_PPM,
    hw_tolerance_micro_nats: int = DEFAULT_HW_TOLERANCE_MICRO_NATS,
) -> tuple[dict[str, Any], str]:
    """Sublinear O(k) beacon-derived window spot-check with anytime-valid e-process adjudication.

    Instead of re-evaluating the entire corpus, maps the `k` drand-challenged
    positions to their <= k unique source windows, runs model forward passes ONLY
    on those windows, checks Merkle/MST inclusion proofs, and runs `SpotCheckEProcess`
    over `(committed_nll, recomputed_nll)` pairs.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .harness import _select_device_and_dtype, resolve_model_snapshot

    receipt_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
    ok, target_digest = verify_receipt(receipt_dict)
    if not ok:
        raise ValueError(f"Target receipt failed verification: {target_digest}")

    check_beacon_ordering(receipt_dict["timestamp"], beacon.timestamp_unix)

    leaves_u64 = load_nll_leaves(leaves_path, verify_meta=True)
    total_positions = int(receipt_dict["total_positions"])
    if len(leaves_u64) != total_positions:
        raise ValueError(
            f"Leaves count ({len(leaves_u64)}) != receipt total_positions ({total_positions})"
        )

    nll_merkle_root = str(receipt_dict["nll_merkle_root"])
    positions = derive_challenge_positions(
        beacon.randomness,
        target_digest,
        nll_merkle_root,
        total_positions,
        num_challenges=num_challenges,
    )

    # Verify corpus commitment matches receipt
    commitment, docs_with_domains = load_corpus_snapshot_with_domains(corpus_dir)
    if commitment.merkle_root != receipt_dict["corpus_merkle_root"]:
        raise ValueError("Corpus snapshot merkle_root does not match target receipt")

    spec = parse_scoring_spec(receipt_dict["scoring_spec"])
    is_v02 = receipt_dict.get("receipt_format") == RECEIPT_FORMAT_V02

    snapshot_dir, _ = resolve_model_snapshot(
        str(receipt_dict["model"]), revision=str(receipt_dict["model_revision"])
    )
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_dir), local_files_only=True)

    # Build deterministic position -> (win_idx, offset_in_window) index without running the model
    target_set = set(positions)
    windows_needed: dict[int, list[int]] = {}
    pos_to_win: dict[int, tuple[int, int]] = {}
    cursor = 0
    win_idx = 0
    for doc, _domain in docs_with_domains:
        if not document_passes_filter(doc, spec):
            continue
        token_ids = tokenizer.encode(doc)
        for win in split_document_windows(token_ids, spec):
            win_len = len(win) - 1
            win_end = cursor + win_len
            for pos in target_set:
                if cursor <= pos < win_end:
                    windows_needed[win_idx] = win
                    pos_to_win[pos] = (win_idx, pos - cursor)
            cursor = win_end
            win_idx += 1
            if cursor >= total_positions:
                break
        if cursor >= total_positions:
            break

    total_windows = win_idx
    if len(pos_to_win) != len(positions):
        raise ValueError(
            f"Could only map {len(pos_to_win)}/{len(positions)} challenged positions to corpus windows"
        )

    dev, dtype = _select_device_and_dtype(
        device,
        pinned_dtype=spec.dtype if isinstance(spec, ScoringSpecV02) else None,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot_dir), local_files_only=True, torch_dtype=dtype
    )
    model.eval()
    model.to(dev)

    recomputed_by_win: dict[int, list[int]] = {}
    with torch.no_grad():
        for w_idx, win in sorted(windows_needed.items()):
            input_tensor = torch.tensor([win], dtype=torch.long, device=dev)
            logits = model(input_ids=input_tensor).logits[0]
            recomputed_by_win[w_idx] = compute_window_nlls_micro_nats(logits, input_tensor[0])

    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    tree = MerkleTree([encode_u64_le(v) for v in leaves_u64])
    sum_tree = MerkleSumTree(leaves_u64) if is_v02 else None
    expected_sum_root = str(receipt_dict.get("nll_sum_merkle_root", ""))
    expected_total_nll = int(receipt_dict["total_nll_micro_nats"])

    pairs: list[tuple[int, int]] = []
    position_results: list[dict[str, Any]] = []
    all_proofs_ok = True
    for pos in positions:
        committed = leaves_u64[pos]
        w_idx, off = pos_to_win[pos]
        recomputed = recomputed_by_win[w_idx][off]
        pairs.append((committed, recomputed))

        proof_ok = MerkleTree.verify_proof(encode_u64_le(committed), tree.prove(pos), nll_merkle_root)
        if is_v02 and sum_tree is not None:
            proof_ok = proof_ok and MerkleSumTree.verify_proof(
                committed, sum_tree.prove(pos), expected_sum_root, expected_total_nll, total_positions
            )
        if not proof_ok:
            all_proofs_ok = False
        position_results.append(
            {
                "committed_nll_micro_nats": committed,
                "diff_micro_nats": recomputed - committed,
                "position": pos,
                "proof_verified": proof_ok,
                "recomputed_nll_micro_nats": recomputed,
                "window_index": w_idx,
            }
        )

    ep_transcript = adjudicate_spot_check(
        pairs,
        alpha_ppm=alpha_ppm,
        hw_tolerance_micro_nats=hw_tolerance_micro_nats,
    )
    roots_ok = tree.root_hex == nll_merkle_root
    if is_v02 and sum_tree is not None:
        roots_ok = roots_ok and (sum_tree.root_hex == expected_sum_root) and (sum_tree.total_sum == expected_total_nll)

    overall_pass = all_proofs_ok and roots_ok and (not ep_transcript.rejected)
    speedup_x100 = int(round((total_windows / max(1, len(windows_needed))) * 100))

    priv_key, pubkey_hex = load_or_create_keypair(key_path)
    prev_digest = read_chain_head(chain_head_path) if chain_head_path else None

    payload: dict[str, Any] = {
        "claim_ceiling": CLAIM_CEILING,
        "derived_positions": positions,
        "drand_randomness": beacon.randomness,
        "drand_round": beacon.round,
        "drand_timestamp": beacon.timestamp_iso,
        "eprocess_transcript": ep_transcript.to_dict(),
        "num_challenges": len(positions),
        "overall_pass": overall_pass,
        "position_results": position_results,
        "prev_challenge_digest": prev_digest,
        "pubkey_hex": pubkey_hex,
        "receipt_format": SPOTCHECK_RECEIPT_FORMAT,
        "speedup_factor_x100": speedup_x100,
        "target_model": receipt_dict["model"],
        "target_nll_merkle_root": nll_merkle_root,
        "target_receipt_digest": target_digest,
        "target_receipt_timestamp": receipt_dict["timestamp"],
        "target_total_positions": total_positions,
        "timestamp": utc_now_iso(),
        "total_windows": total_windows,
        "windows_reexecuted": len(windows_needed),
    }
    payload["signature"] = priv_key.sign(canonical_json_bytes(payload)).hex()
    digest = canonical_digest(payload)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if chain_head_path is not None:
        write_chain_head(chain_head_path, digest)

    return payload, digest
