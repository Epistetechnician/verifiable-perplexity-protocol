"""Sigstore / Rekor public transparency-log anchoring & offline RFC-6962 verification.

Anchors the SHA-256 digest of a signed VPPReceipt into Rekor (`hashedrekord` v0.0.1)
so the receipt's existence is publicly, immutably timestamped before any challenge
beacon round occurs. Verification checks:
1. Artifact SHA-256 in the Rekor entry body matches SHA256(canonical_json_bytes(receipt_without_rekor_anchor)).
2. The entry's Ed25519/ECDSA signature over the artifact digest is valid.
3. The RFC-6962 Merkle inclusion proof (`0x00 || body_bytes`, `0x01 || left || right`)
   reconstructs the exact `rootHash` in `inclusionProof` and matches the checkpoint's
   base64-encoded root hash.
"""

from __future__ import annotations

import base64
import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519

from .canon import canonical_json_bytes

DEFAULT_REKOR_URL = "https://rekor.sigstore.dev"


def receipt_anchor_sha256(receipt_dict: dict[str, Any]) -> str:
    """Compute SHA-256 hex of the canonical signed receipt (excluding `rekor_anchor`)."""
    without_anchor = {k: v for k, v in receipt_dict.items() if k != "rekor_anchor"}
    return hashlib.sha256(canonical_json_bytes(without_anchor)).hexdigest()


def rfc6962_leaf_hash(leaf_bytes: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + leaf_bytes).digest()


def rfc6962_node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def verify_rfc6962_inclusion_proof(
    leaf_hash: bytes,
    log_index: int,
    tree_size: int,
    audit_hashes_hex: list[str],
    expected_root_hex: str,
) -> tuple[bool, str]:
    """Verify an RFC-6962 Merkle tree inclusion proof offline."""
    if log_index < 0 or tree_size <= 0 or log_index >= tree_size:
        return False, f"Invalid log_index={log_index} for tree_size={tree_size}"

    try:
        proof = [bytes.fromhex(h) for h in audit_hashes_hex]
        expected_root = bytes.fromhex(expected_root_hex)
    except ValueError as exc:
        return False, f"Malformed hex in inclusion proof: {exc}"

    fn = log_index
    sn = tree_size - 1
    r = leaf_hash

    for p in proof:
        if sn == 0:
            return False, "Inclusion proof has extra sibling hashes"
        if (fn & 1) == 1 or fn == sn:
            r = rfc6962_node_hash(p, r)
            while (fn & 1) == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            r = rfc6962_node_hash(r, p)
        fn >>= 1
        sn >>= 1

    if sn != 0:
        return False, "Inclusion proof terminated early (sn != 0)"
    if r != expected_root:
        return False, f"RFC-6962 root mismatch: computed {r.hex()}, expected {expected_root.hex()}"
    return True, "OK"


def _parse_checkpoint_root_hex(checkpoint: str) -> str | None:
    """Extract the hex root hash from a signed Rekor note checkpoint (line index 2)."""
    lines = checkpoint.strip().splitlines()
    if len(lines) < 3:
        return None
    try:
        raw = base64.b64decode(lines[2].strip())
        if len(raw) == 32:
            return raw.hex()
    except Exception:
        return None
    return None


def anchor_receipt_to_rekor(
    receipt_dict: dict[str, Any],
    *,
    rekor_url: str = DEFAULT_REKOR_URL,
    signing_key_path: Path | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Submit a `hashedrekord` v0.0.1 entry for `receipt_dict` to Sigstore Rekor."""
    digest_hex = receipt_anchor_sha256(receipt_dict)
    digest_bytes = bytes.fromhex(digest_hex)

    # Use ECDSA P-256 (universally accepted by Rekor hashedrekord v0.0.1)
    if signing_key_path is not None and signing_key_path.exists():
        sk = serialization.load_pem_private_key(signing_key_path.read_bytes(), password=None)
    else:
        sk = ec.generate_private_key(ec.SECP256R1())
        if signing_key_path is not None:
            signing_key_path.parent.mkdir(parents=True, exist_ok=True)
            signing_key_path.write_bytes(
                sk.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                )
            )
            try:
                signing_key_path.chmod(0o600)
            except OSError:
                pass

    pub_pem = sk.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    if isinstance(sk, ec.EllipticCurvePrivateKey):
        # hashedrekord signs the raw artifact bytes (here we sign the canonical receipt bytes)
        without_anchor = {k: v for k, v in receipt_dict.items() if k != "rekor_anchor"}
        sig = sk.sign(canonical_json_bytes(without_anchor), ec.ECDSA(hashes.SHA256()))
    elif isinstance(sk, ed25519.Ed25519PrivateKey):
        sig = sk.sign(digest_bytes)
    else:
        raise TypeError(f"Unsupported Rekor signing key type: {type(sk)}")

    entry_req = {
        "apiVersion": "0.0.1",
        "kind": "hashedrekord",
        "spec": {
            "data": {
                "hash": {
                    "algorithm": "sha256",
                    "value": digest_hex,
                }
            },
            "signature": {
                "content": base64.b64encode(sig).decode("ascii"),
                "publicKey": {
                    "content": base64.b64encode(pub_pem).decode("ascii"),
                },
            },
        },
    }

    url = f"{rekor_url.rstrip('/')}/api/v1/log/entries"
    req = urllib.request.Request(
        url,
        data=json.dumps(entry_req).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "abzu-vpp/0.3",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_json = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Rekor submission failed (HTTP {exc.code}): {body}") from exc

    if not isinstance(resp_json, dict) or len(resp_json) != 1:
        raise RuntimeError(f"Unexpected Rekor response format: {resp_json}")

    uuid, entry = next(iter(resp_json.items()))
    return {
        "rekor_url": rekor_url.rstrip("/"),
        "uuid": uuid,
        "logIndex": int(entry["logIndex"]),
        "logID": str(entry["logID"]),
        "integratedTime": int(entry["integratedTime"]),
        "body": str(entry["body"]),
        "inclusionProof": entry.get("verification", {}).get("inclusionProof"),
        "signedEntryTimestamp": entry.get("verification", {}).get("signedEntryTimestamp"),
    }


def verify_rekor_anchor(
    receipt_dict: dict[str, Any], anchor: dict[str, Any]
) -> tuple[bool, str]:
    """Verify a Rekor transparency-log anchor offline against `receipt_dict`."""
    try:
        body_b64 = str(anchor["body"])
        body_bytes = base64.b64decode(body_b64)
        body_json = json.loads(body_bytes.decode("utf-8"))
    except Exception as exc:
        return False, f"Malformed Rekor anchor body: {exc}"

    if body_json.get("kind") != "hashedrekord":
        return False, f"Unsupported Rekor entry kind: {body_json.get('kind')!r}"

    expected_sha256 = receipt_anchor_sha256(receipt_dict)
    entry_hash = body_json.get("spec", {}).get("data", {}).get("hash", {})
    if entry_hash.get("algorithm") != "sha256" or entry_hash.get("value") != expected_sha256:
        return (
            False,
            f"Rekor anchored SHA-256 ({entry_hash.get('value')}) does not match receipt ({expected_sha256})",
        )

    # Verify the signature embedded inside the Rekor entry body
    try:
        sig_spec = body_json["spec"]["signature"]
        sig_bytes = base64.b64decode(sig_spec["content"])
        pub_pem = base64.b64decode(sig_spec["publicKey"]["content"])
        pub_key = serialization.load_pem_public_key(pub_pem)
        without_anchor = {k: v for k, v in receipt_dict.items() if k != "rekor_anchor"}
        canonical_bytes = canonical_json_bytes(without_anchor)
        if isinstance(pub_key, ec.EllipticCurvePublicKey):
            pub_key.verify(sig_bytes, canonical_bytes, ec.ECDSA(hashes.SHA256()))
        elif isinstance(pub_key, ed25519.Ed25519PublicKey):
            pub_key.verify(sig_bytes, bytes.fromhex(expected_sha256))
        else:
            return False, f"Unsupported Rekor public key type: {type(pub_key)}"
    except (KeyError, ValueError, TypeError, InvalidSignature) as exc:
        return False, f"Rekor entry signature verification failed: {exc}"

    # Verify RFC-6962 Merkle inclusion proof offline
    proof = anchor.get("inclusionProof")
    if not isinstance(proof, dict):
        return False, "Rekor anchor missing inclusionProof"

    leaf_hash = rfc6962_leaf_hash(body_bytes)
    ok, msg = verify_rfc6962_inclusion_proof(
        leaf_hash=leaf_hash,
        log_index=int(proof["logIndex"]),
        tree_size=int(proof["treeSize"]),
        audit_hashes_hex=list(proof.get("hashes", [])),
        expected_root_hex=str(proof["rootHash"]),
    )
    if not ok:
        return False, f"Rekor RFC-6962 inclusion proof failed: {msg}"

    # Cross-check checkpoint root hash if present
    checkpoint = proof.get("checkpoint")
    if isinstance(checkpoint, str) and checkpoint.strip():
        cp_root = _parse_checkpoint_root_hex(checkpoint)
        if cp_root is not None and cp_root != str(proof["rootHash"]):
            return False, f"Rekor checkpoint root ({cp_root}) != inclusionProof rootHash ({proof['rootHash']})"

    return True, f"Rekor logIndex={anchor.get('logIndex')} integratedTime={anchor.get('integratedTime')}"
