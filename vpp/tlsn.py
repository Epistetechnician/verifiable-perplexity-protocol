"""Real TLSNotary (MPC-TLS / zkTLS) prover & verifier adapter for VPP-Closed (T1.5).

Supports two explicit attestation modes so receipts never overclaim trust:
  1. ``mpc-tls-verified``: Runs an external ``tlsn-prover`` binary against a
     TLSNotary notary server to produce a redacted MPC-TLS presentation
     (hiding ``Authorization`` and private prompt bytes), and verifies it via
     ``tlsn-verifier`` against a pinned ``notary_pubkey_hex`` and ``server_name``.
  2. ``redacted-digest-commitment``: Fallback local BLAKE3 commitment over
     API response digests when no ``tlsn-prover`` binary is configured.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .canon import blake3_hex


@dataclass
class TLSNotaryPresentation:
    """Single MPC-TLS attested HTTP transcript produced by ``tlsn-prover``."""

    server_name: str
    notary_url: str
    notary_pubkey_hex: str
    presentation_sha256: str
    response_blake3: str
    redacted_headers: list[str]
    prompt_redacted: bool
    verified_offline: bool
    presentation_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "server_name": self.server_name,
            "notary_url": self.notary_url,
            "notary_pubkey_hex": self.notary_pubkey_hex,
            "presentation_sha256": self.presentation_sha256,
            "response_blake3": self.response_blake3,
            "redacted_headers": list(self.redacted_headers),
            "prompt_redacted": self.prompt_redacted,
            "verified_offline": self.verified_offline,
        }
        if self.presentation_path is not None:
            d["presentation_path"] = self.presentation_path
        return d


class TLSNotaryProverClient:
    """Subprocess adapter for external ``tlsn-prover`` and ``tlsn-verifier`` CLIs."""

    def __init__(
        self,
        *,
        server_name: str,
        notary_url: str,
        notary_pubkey_hex: str,
        prover_bin: str = "tlsn-prover",
        verifier_bin: str = "tlsn-verifier",
        presentations_dir: Path | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.server_name = server_name
        self.notary_url = notary_url
        self.notary_pubkey_hex = notary_pubkey_hex
        self.prover_bin = prover_bin
        self.verifier_bin = verifier_bin
        self.presentations_dir = presentations_dir
        self.timeout = timeout
        self.presentations: list[TLSNotaryPresentation] = []

    @staticmethod
    def is_available(prover_bin: str = "tlsn-prover") -> bool:
        return shutil.which(prover_bin) is not None or Path(prover_bin).is_file()

    def prove_request(
        self,
        *,
        url: str,
        request_body: dict[str, Any],
        api_key: str | None = None,
        probe_index: int = 0,
    ) -> tuple[dict[str, Any], TLSNotaryPresentation]:
        """Execute an HTTPS request through ``tlsn-prover`` with key & prompt redaction.

        Expects ``tlsn-prover`` to accept:
          ``--url <url> --server-name <host> --notary-url <notary>
            --redact-header Authorization --redact-json-key messages --redact-json-key prompt
            --request-file <json> --output-presentation <file.tlsn> --output-response <resp.json>``
        Passing ``api_key`` via ``VPP_TLSN_API_KEY`` env var (never CLI argv) prevents
        process-table secret leakage.
        """
        out_dir = self.presentations_dir
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            pres_path = out_dir / f"probe_{probe_index:04d}.tlsn"
            persist = True
        else:
            persist = False
            pres_path = None

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            req_path = tmp_path / "request.json"
            resp_path = tmp_path / "response.json"
            if pres_path is None:
                pres_path = tmp_path / f"probe_{probe_index:04d}.tlsn"
            req_path.write_text(json.dumps(request_body), encoding="utf-8")

            env = dict(**__import__("os").environ)
            if api_key:
                env["VPP_TLSN_API_KEY"] = api_key

            cmd = [
                self.prover_bin,
                "--url",
                url,
                "--server-name",
                self.server_name,
                "--notary-url",
                self.notary_url,
                "--redact-header",
                "Authorization",
                "--redact-json-key",
                "messages",
                "--redact-json-key",
                "prompt",
                "--request-file",
                str(req_path),
                "--output-presentation",
                str(pres_path),
                "--output-response",
                str(resp_path),
            ]
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"tlsn-prover failed (rc={proc.returncode}): {proc.stderr.strip()}"
                )
            if not pres_path.exists() or not resp_path.exists():
                raise RuntimeError("tlsn-prover did not emit presentation and response files")

            pres_bytes = pres_path.read_bytes()
            resp_bytes = resp_path.read_bytes()
            pres_sha256 = hashlib.sha256(pres_bytes).hexdigest()
            resp_b3 = blake3_hex(resp_bytes)
            resp_json = json.loads(resp_bytes.decode("utf-8"))

            verified = self.verify_presentation_file(pres_path)
            pres = TLSNotaryPresentation(
                server_name=self.server_name,
                notary_url=self.notary_url,
                notary_pubkey_hex=self.notary_pubkey_hex,
                presentation_sha256=pres_sha256,
                response_blake3=resp_b3,
                redacted_headers=["Authorization"],
                prompt_redacted=True,
                verified_offline=verified,
                presentation_path=str(pres_path) if persist else None,
            )
            self.presentations.append(pres)
            return resp_json, pres

    def verify_presentation_file(self, pres_path: Path) -> bool:
        """Verify a ``.tlsn`` MPC-TLS presentation using ``tlsn-verifier``."""
        if not self.is_available(self.verifier_bin):
            return False
        cmd = [
            self.verifier_bin,
            "--presentation",
            str(pres_path),
            "--expected-server",
            self.server_name,
            "--notary-pubkey",
            self.notary_pubkey_hex,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        return proc.returncode == 0

    def build_attestation(self) -> dict[str, Any]:
        """Build a canonical ``tlsn_attestation`` block binding all MPC-TLS probes."""
        all_verified = bool(self.presentations) and all(
            p.verified_offline for p in self.presentations
        )
        root = blake3_hex(
            "|".join(p.presentation_sha256 for p in self.presentations).encode("utf-8")
        )
        return {
            "protocol": "tlsnotary-mpc-tls",
            "mode": "mpc-tls-verified" if all_verified else "mpc-tls-unverified",
            "server_name": self.server_name,
            "notary_url": self.notary_url,
            "notary_pubkey_hex": self.notary_pubkey_hex,
            "probe_count": len(self.presentations),
            "presentations_merkle_digest": root,
            "redacted_fields": ["Authorization", "messages", "prompt"],
            "presentations": [p.to_dict() for p in self.presentations],
        }


def verify_tlsn_attestation(
    att: dict[str, Any],
    *,
    verifier_bin: str | None = None,
    expected_notary_pubkey_hex: str | None = None,
) -> tuple[bool, str]:
    """Validate a ``tlsn_attestation`` block on a ``ClosedSpotCheckReceipt``."""
    if not isinstance(att, dict):
        return False, "tlsn_attestation must be an object"
    mode = att.get("mode")
    protocol = att.get("protocol")
    if mode == "redacted-digest-commitment" or (
        mode is None and protocol == "vpp-redacted-transcript-commitment"
    ):
        server = att.get("server_name") or att.get("server_host")
        digest = att.get("transcript_merkle_digest") or att.get("responses_merkle_digest_blake3")
        if not server or not digest:
            return False, "redacted-digest-commitment missing server or digest"
        return True, f"redacted-digest-commitment ({server})"
    if mode not in ("mpc-tls-verified", "mpc-tls-unverified"):
        return False, f"unsupported tlsn_attestation mode: {mode!r}"

    if not att.get("server_name") or not att.get("notary_pubkey_hex"):
        return False, "mpc-tls attestation missing server_name or notary_pubkey_hex"
    if (
        expected_notary_pubkey_hex
        and att.get("notary_pubkey_hex") != expected_notary_pubkey_hex
    ):
        return False, "notary_pubkey_hex mismatch"

    presentations = att.get("presentations", [])
    if not isinstance(presentations, list) or len(presentations) != att.get("probe_count"):
        return False, "presentations count mismatch"

    expected_root = blake3_hex(
        "|".join(p["presentation_sha256"] for p in presentations).encode("utf-8")
    )
    if att.get("presentations_merkle_digest") != expected_root:
        return False, "presentations_merkle_digest mismatch"

    if mode == "mpc-tls-verified":
        if not all(p.get("verified_offline") is True for p in presentations):
            return False, "mpc-tls-verified claimed but not all presentations verified"

    if verifier_bin is not None:
        for p in presentations:
            pp = p.get("presentation_path")
            if not pp or not Path(pp).is_file():
                return False, f"presentation file missing for CLI verification: {pp}"
            if hashlib.sha256(Path(pp).read_bytes()).hexdigest() != p["presentation_sha256"]:
                return False, f"presentation file sha256 mismatch: {pp}"
            proc = subprocess.run(
                [
                    verifier_bin,
                    "--presentation",
                    str(pp),
                    "--expected-server",
                    str(att["server_name"]),
                    "--notary-pubkey",
                    str(att["notary_pubkey_hex"]),
                ],
                capture_output=True,
                text=True,
                timeout=60.0,
            )
            if proc.returncode != 0:
                return False, f"tlsn-verifier rejected {pp}: {proc.stderr.strip()}"

    return True, f"{mode} ({att['server_name']}, {len(presentations)} presentations)"
