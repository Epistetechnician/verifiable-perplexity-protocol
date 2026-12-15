"""Post-quantum hybrid signatures for VPP v0.3 (ML-DSA-87 + SLH-DSA).

Provides defense-in-depth multi-signature bundles over canonical VPP receipts:
- ML-DSA-87 (NIST FIPS 204, Module-LWE lattice, Level 5) via `cryptography`
- SLH-DSA-SHA2-128s (NIST FIPS 205, stateless hash-based) via OpenSSL 3.5+/4.x

Combined with Ed25519 on `VPPReceipt`, a forged receipt requires simultaneously
breaking classical elliptic curves, structured lattices, AND SHA-256/SHAKE hashes.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import mldsa

MLDSA_ALGORITHM = "ML-DSA-87"
DEFAULT_SLH_DSA_ALGORITHM = "SLH-DSA-SHA2-128s"
SUPPORTED_SLH_DSA_ALGORITHMS = frozenset(
    {
        "SLH-DSA-SHA2-128s",
        "SLH-DSA-SHA2-128f",
        "SLH-DSA-SHA2-192s",
        "SLH-DSA-SHA2-192f",
        "SLH-DSA-SHA2-256s",
        "SLH-DSA-SHA2-256f",
        "SLH-DSA-SHAKE-128s",
        "SLH-DSA-SHAKE-128f",
        "SLH-DSA-SHAKE-192s",
        "SLH-DSA-SHAKE-192f",
        "SLH-DSA-SHAKE-256s",
        "SLH-DSA-SHAKE-256f",
    }
)


def _openssl_bin() -> str:
    path = shutil.which("openssl")
    if not path:
        raise RuntimeError("openssl binary not found on PATH (required for SLH-DSA)")
    return path


def slh_dsa_available(algorithm: str = DEFAULT_SLH_DSA_ALGORITHM) -> bool:
    """Return True if local OpenSSL supports the requested FIPS 205 SLH-DSA set."""
    if algorithm not in SUPPORTED_SLH_DSA_ALGORITHMS:
        return False
    exe = shutil.which("openssl")
    if not exe:
        return False
    proc = subprocess.run(
        [exe, "list", "-signature-algorithms"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and algorithm.lower() in proc.stdout.lower()


@dataclass
class MLDSA87Keypair:
    sk: mldsa.MLDSA87PrivateKey

    @classmethod
    def generate(cls) -> "MLDSA87Keypair":
        return cls(sk=mldsa.MLDSA87PrivateKey.generate())

    @classmethod
    def load_or_create(cls, path: Path) -> "MLDSA87Keypair":
        if path.exists():
            raw = path.read_bytes()
            loaded = serialization.load_pem_private_key(raw, password=None)
            if not isinstance(loaded, mldsa.MLDSA87PrivateKey):
                raise ValueError(f"Expected ML-DSA-87 private key in {path}")
            return cls(sk=loaded)
        kp = cls.generate()
        path.parent.mkdir(parents=True, exist_ok=True)
        pem = kp.sk.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        path.write_bytes(pem)
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return kp

    @property
    def pubkey_hex(self) -> str:
        return self.sk.public_key().public_bytes_raw().hex()

    def sign_dict(self, message: bytes) -> dict[str, str]:
        sig = self.sk.sign(message)
        return {
            "algorithm": MLDSA_ALGORITHM,
            "pubkey_hex": self.pubkey_hex,
            "signature_hex": sig.hex(),
        }


def verify_mldsa87(message: bytes, entry: dict[str, Any]) -> tuple[bool, str]:
    """Verify a FIPS 204 ML-DSA-87 signature dict over raw message bytes."""
    if entry.get("algorithm") != MLDSA_ALGORITHM:
        return False, f"Unsupported ML-DSA algorithm: {entry.get('algorithm')!r}"
    try:
        pub_bytes = bytes.fromhex(str(entry["pubkey_hex"]))
        sig_bytes = bytes.fromhex(str(entry["signature_hex"]))
        pk = mldsa.MLDSA87PublicKey.from_public_bytes(pub_bytes)
        pk.verify(sig_bytes, message)
        return True, "OK"
    except (KeyError, ValueError, TypeError, InvalidSignature) as exc:
        return False, f"ML-DSA-87 verification failed: {exc}"


@dataclass
class SLHDSAKeypair:
    algorithm: str
    private_pem: bytes
    public_der: bytes

    @classmethod
    def generate(cls, algorithm: str = DEFAULT_SLH_DSA_ALGORITHM) -> "SLHDSAKeypair":
        if algorithm not in SUPPORTED_SLH_DSA_ALGORITHMS:
            raise ValueError(f"Unsupported SLH-DSA algorithm: {algorithm}")
        exe = _openssl_bin()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sk_path = tdir / "sk.pem"
            pk_path = tdir / "pk.der"
            subprocess.run(
                [exe, "genpkey", "-algorithm", algorithm, "-out", str(sk_path)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    exe,
                    "pkey",
                    "-in",
                    str(sk_path),
                    "-pubout",
                    "-outform",
                    "DER",
                    "-out",
                    str(pk_path),
                ],
                check=True,
                capture_output=True,
            )
            return cls(
                algorithm=algorithm,
                private_pem=sk_path.read_bytes(),
                public_der=pk_path.read_bytes(),
            )

    @classmethod
    def load_or_create(
        cls, path: Path, algorithm: str = DEFAULT_SLH_DSA_ALGORITHM
    ) -> "SLHDSAKeypair":
        if path.exists():
            exe = _openssl_bin()
            pem = path.read_bytes()
            with tempfile.TemporaryDirectory() as tmp:
                tdir = Path(tmp)
                sk_path = tdir / "sk.pem"
                pk_path = tdir / "pk.der"
                sk_path.write_bytes(pem)
                subprocess.run(
                    [
                        exe,
                        "pkey",
                        "-in",
                        str(sk_path),
                        "-pubout",
                        "-outform",
                        "DER",
                        "-out",
                        str(pk_path),
                    ],
                    check=True,
                    capture_output=True,
                )
                return cls(
                    algorithm=algorithm,
                    private_pem=pem,
                    public_der=pk_path.read_bytes(),
                )
        kp = cls.generate(algorithm=algorithm)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(kp.private_pem)
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return kp

    @property
    def pubkey_hex(self) -> str:
        return self.public_der.hex()

    def sign_dict(self, message: bytes) -> dict[str, str]:
        exe = _openssl_bin()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            sk_path = tdir / "sk.pem"
            msg_path = tdir / "msg.bin"
            sig_path = tdir / "sig.bin"
            sk_path.write_bytes(self.private_pem)
            msg_path.write_bytes(message)
            subprocess.run(
                [
                    exe,
                    "pkeyutl",
                    "-sign",
                    "-inkey",
                    str(sk_path),
                    "-rawin",
                    "-in",
                    str(msg_path),
                    "-out",
                    str(sig_path),
                ],
                check=True,
                capture_output=True,
            )
            return {
                "algorithm": self.algorithm,
                "pubkey_der_hex": self.pubkey_hex,
                "signature_hex": sig_path.read_bytes().hex(),
            }


def verify_slh_dsa(message: bytes, entry: dict[str, Any]) -> tuple[bool, str]:
    """Verify a FIPS 205 SLH-DSA signature dict over raw message bytes."""
    alg = str(entry.get("algorithm", ""))
    if alg not in SUPPORTED_SLH_DSA_ALGORITHMS:
        return False, f"Unsupported SLH-DSA algorithm: {alg!r}"
    try:
        pub_der = bytes.fromhex(str(entry["pubkey_der_hex"]))
        sig_bytes = bytes.fromhex(str(entry["signature_hex"]))
    except (KeyError, ValueError, TypeError) as exc:
        return False, f"Malformed SLH-DSA fields: {exc}"

    exe = _openssl_bin()
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        pk_path = tdir / "pk.der"
        msg_path = tdir / "msg.bin"
        sig_path = tdir / "sig.bin"
        pk_path.write_bytes(pub_der)
        msg_path.write_bytes(message)
        sig_path.write_bytes(sig_bytes)
        proc = subprocess.run(
            [
                exe,
                "pkeyutl",
                "-verify",
                "-pubin",
                "-keyform",
                "DER",
                "-inkey",
                str(pk_path),
                "-rawin",
                "-in",
                str(msg_path),
                "-sigfile",
                str(sig_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            return False, f"{alg} verification failed: {err or 'invalid signature'}"
        return True, "OK"


def sign_pq_bundle(
    message: bytes,
    *,
    mldsa_keypair: MLDSA87Keypair | None = None,
    slh_dsa_keypair: SLHDSAKeypair | None = None,
) -> dict[str, Any]:
    """Build a post-quantum multi-signature bundle over `message`."""
    bundle: dict[str, Any] = {}
    if mldsa_keypair is not None:
        bundle["mldsa87"] = mldsa_keypair.sign_dict(message)
    if slh_dsa_keypair is not None:
        bundle["slh_dsa"] = slh_dsa_keypair.sign_dict(message)
    if not bundle:
        raise ValueError("At least one PQ keypair (ML-DSA-87 or SLH-DSA) must be provided")
    return bundle


def verify_pq_bundle(message: bytes, bundle: dict[str, Any]) -> tuple[bool, str]:
    """Verify every post-quantum signature present in `bundle`."""
    if not isinstance(bundle, dict) or not bundle:
        return False, "pq_signatures must be a non-empty object"
    verified: list[str] = []
    if "mldsa87" in bundle:
        ok, msg = verify_mldsa87(message, bundle["mldsa87"])
        if not ok:
            return False, msg
        verified.append(MLDSA_ALGORITHM)
    if "slh_dsa" in bundle:
        ok, msg = verify_slh_dsa(message, bundle["slh_dsa"])
        if not ok:
            return False, msg
        verified.append(str(bundle["slh_dsa"].get("algorithm", "SLH-DSA")))
    if not verified:
        return False, f"No recognized PQ signatures in pq_signatures: {sorted(bundle.keys())}"
    return True, f"Verified PQ signatures: {', '.join(verified)}"
