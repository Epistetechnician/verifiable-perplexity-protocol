"""VPP v0.1 receipt schema, hash-chaining, and Ed25519 sign/verify.

Note: v0.1 uses an Ed25519 development signing key stored under `keys/vpp_dev_ed25519.pem`.
Post-quantum ML-DSA-87 signatures (per RFC-008) are future work.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .canon import blake3_hex, canonical_digest, canonical_json_bytes
from .scoring import verify_aggregate_math

RECEIPT_FORMAT = "vpp-receipt-0.1"
RECEIPT_FORMAT_V02 = "vpp-receipt-0.2"
SUPPORTED_RECEIPT_FORMATS = (RECEIPT_FORMAT, RECEIPT_FORMAT_V02)
CLAIM_CEILING = "MachineAttested-T1-OpenWeight"


def load_or_create_keypair(key_path: Path) -> tuple[Ed25519PrivateKey, str]:
    """Load an Ed25519 private key from PEM, or generate one on first use."""
    if key_path.exists():
        priv = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
        if not isinstance(priv, Ed25519PrivateKey):
            raise TypeError(f"Expected Ed25519 key at {key_path}")
    else:
        key_path.parent.mkdir(parents=True, exist_ok=True)
        priv = Ed25519PrivateKey.generate()
        pem = priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        key_path.write_bytes(pem)
        key_path.chmod(0o600)

    pub_bytes = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return priv, pub_bytes.hex()


def read_chain_head(chain_head_path: Path) -> str | None:
    if not chain_head_path.exists():
        return None
    val = chain_head_path.read_text(encoding="utf-8").strip()
    return val if val else None


def write_chain_head(chain_head_path: Path, digest_hex: str) -> None:
    chain_head_path.parent.mkdir(parents=True, exist_ok=True)
    chain_head_path.write_text(digest_hex + "\n", encoding="utf-8")


@dataclass(frozen=True)
class VPPReceipt:
    receipt_format: str
    corpus_merkle_root: str
    corpus_commitment: dict[str, Any]
    scoring_spec_hash: str
    scoring_spec: dict[str, Any]
    model: str
    model_revision: str
    model_weights_sha256: str
    tokenizer_hash: str
    harness_version: str
    nll_merkle_root: str
    total_positions: int
    total_utf8_bytes: int
    total_nll_micro_nats: int
    bits_per_byte_micro: int
    mean_nll_per_token_micro_nats: int
    wall_clock_seconds: int
    hardware: str
    timestamp: str
    prev_receipt_digest: str | None
    signature: str
    pubkey_hex: str
    claim_ceiling: str
    caveats: list[str]
    # Optional v0.2 fields (omitted from serialization when None for v0.1 backward compat)
    nll_sum_merkle_root: str | None = None
    env_versions: dict[str, Any] | None = None
    domain_metrics: dict[str, Any] | None = None
    canary_audit: dict[str, Any] | None = None
    # Optional v0.3 cryptographic hardening fields (ML-DSA-87 + SLH-DSA + Rekor anchor)
    pq_signatures: dict[str, Any] | None = None
    rekor_anchor: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for opt in (
            "nll_sum_merkle_root",
            "env_versions",
            "domain_metrics",
            "canary_audit",
            "pq_signatures",
            "rekor_anchor",
        ):
            if d[opt] is None:
                del d[opt]
        return d

    def digest(self) -> str:
        """BLAKE3 digest of the full signed canonical receipt."""
        return canonical_digest(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VPPReceipt":
        kwargs: dict[str, Any] = {}
        for k in cls.__dataclass_fields__:
            if k in d:
                kwargs[k] = d[k]
        return cls(**kwargs)


def _unsigned_payload(receipt_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in receipt_dict.items()
        if k not in ("signature", "pq_signatures", "rekor_anchor")
    }


def sign_receipt(
    unsigned_fields: dict[str, Any],
    private_key: Ed25519PrivateKey,
    pubkey_hex: str,
    *,
    mldsa_keypair: Any | None = None,
    slh_dsa_keypair: Any | None = None,
) -> VPPReceipt:
    """Attach pubkey_hex, Ed25519 signature, and optional PQ hybrid signatures (ML-DSA-87 + SLH-DSA)."""
    payload = dict(unsigned_fields)
    payload["pubkey_hex"] = pubkey_hex
    payload.pop("signature", None)
    payload.pop("pq_signatures", None)
    payload.pop("rekor_anchor", None)
    msg = canonical_json_bytes(payload)
    sig_hex = private_key.sign(msg).hex()
    payload["signature"] = sig_hex
    if mldsa_keypair is not None or slh_dsa_keypair is not None:
        from .pq import sign_pq_bundle

        payload["pq_signatures"] = sign_pq_bundle(
            msg,
            mldsa_keypair=mldsa_keypair,
            slh_dsa_keypair=slh_dsa_keypair,
        )
    return VPPReceipt.from_dict(payload)


def attach_pq_signatures(
    receipt: VPPReceipt | dict[str, Any],
    *,
    mldsa_keypair: Any | None = None,
    slh_dsa_keypair: Any | None = None,
) -> VPPReceipt:
    """Co-sign an existing signed receipt with ML-DSA-87 and/or SLH-DSA without altering its Ed25519 signature."""
    from .pq import sign_pq_bundle

    d = receipt.to_dict() if isinstance(receipt, VPPReceipt) else dict(receipt)
    msg = canonical_json_bytes(_unsigned_payload(d))
    d["pq_signatures"] = sign_pq_bundle(
        msg,
        mldsa_keypair=mldsa_keypair,
        slh_dsa_keypair=slh_dsa_keypair,
    )
    return VPPReceipt.from_dict(d)


def verify_receipt(
    receipt: VPPReceipt | dict[str, Any],
    *,
    expected_prev_digest: str | None = None,
    check_prev_digest: bool = False,
) -> tuple[bool, str]:
    """Verify Ed25519 signature, internal commitment consistency, and optional chain link."""
    d = receipt.to_dict() if isinstance(receipt, VPPReceipt) else dict(receipt)

    fmt = d.get("receipt_format")
    if fmt not in SUPPORTED_RECEIPT_FORMATS:
        return False, f"Unsupported receipt_format: {fmt}"

    # Check embedded commitment hashes
    if d.get("corpus_commitment", {}).get("merkle_root") != d.get("corpus_merkle_root"):
        return False, "corpus_merkle_root does not match embedded corpus_commitment.merkle_root"

    computed_spec_hash = canonical_digest(d.get("scoring_spec", {}))
    if computed_spec_hash != d.get("scoring_spec_hash"):
        return False, "scoring_spec_hash does not match embedded scoring_spec"

    # Enforce mathematical consistency between global integer sums and reported BPB / mean NLL
    try:
        math_ok, math_msg = verify_aggregate_math(
            int(d["total_nll_micro_nats"]),
            int(d["total_positions"]),
            int(d["total_utf8_bytes"]),
            int(d["mean_nll_per_token_micro_nats"]),
            int(d["bits_per_byte_micro"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return False, f"Malformed aggregate metric fields: {exc}"
    if not math_ok:
        return False, f"Aggregate metric inconsistency: {math_msg}"

    if fmt == RECEIPT_FORMAT_V02:
        mst_root = d.get("nll_sum_merkle_root")
        if not isinstance(mst_root, str) or len(mst_root) != 64:
            return False, "v0.2 receipt missing valid 64-char hex nll_sum_merkle_root"
        env_v = d.get("env_versions")
        if not isinstance(env_v, dict) or not {"python", "torch", "transformers"}.issubset(env_v.keys()):
            return False, "v0.2 receipt missing required env_versions (python, torch, transformers)"

    if check_prev_digest and d.get("prev_receipt_digest") != expected_prev_digest:
        return (
            False,
            f"prev_receipt_digest mismatch: got {d.get('prev_receipt_digest')}, expected {expected_prev_digest}",
        )

    sig_hex = d.get("signature", "")
    pub_hex = d.get("pubkey_hex", "")
    try:
        sig_bytes = bytes.fromhex(sig_hex)
        pub_bytes = bytes.fromhex(pub_hex)
        pub_key = Ed25519PublicKey.from_public_bytes(pub_bytes)
        msg = canonical_json_bytes(_unsigned_payload(d))
        pub_key.verify(sig_bytes, msg)
    except (ValueError, TypeError, InvalidSignature) as exc:
        return False, f"Signature verification failed: {exc}"

    # Verify optional v0.3 post-quantum hybrid signatures (ML-DSA-87 + SLH-DSA)
    if "pq_signatures" in d and d["pq_signatures"] is not None:
        from .pq import verify_pq_bundle

        pq_ok, pq_msg = verify_pq_bundle(msg, d["pq_signatures"])
        if not pq_ok:
            return False, pq_msg

    # Verify optional v0.3 Rekor transparency-log anchor
    if "rekor_anchor" in d and d["rekor_anchor"] is not None:
        from .rekor import verify_rekor_anchor

        rek_ok, rek_msg = verify_rekor_anchor(d, d["rekor_anchor"])
        if not rek_ok:
            return False, rek_msg

    return True, blake3_hex(canonical_json_bytes(d))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_receipt(receipt: VPPReceipt, path: Path) -> str:
    """Write receipt JSON to disk and return its canonical BLAKE3 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(receipt.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return receipt.digest()
