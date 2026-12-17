"""VPP v2 Multi-Metric Frontier Pacing Protocol (`vpp.multi_metric.v1`).

Addresses two post-RFC-008 protocol requirements:
1. Dec 4 multi-metric frontier pacing: pretraining perplexity alone misses
   post-training RL capability gains and Chain-of-Thought (CoT) monitor evasion.
2. Dec 16 post-ECDLP shock: classical-only WebPKI / Ed25519 custody is no longer
   sufficient; receipts must enforce a fail-closed post-quantum / HashPqai floor.

`VppMultiMetricReceipt` binds four fail-closed axes under canonical, float-free
JSON with domain-separated SHA-256 commitments (portable across Python and
browser WebCrypto):
- Axis 1 (Pretraining Loss): RFC-008 VPP receipt SHA-256 + corpus commitment +
  fixed-point cross-entropy & tail supermartingale bound.
- Axis 2 (Post-Training / RL Capability): Zero-contamination pinned Lean 4
  `formal-conjectures` / `erdosproblems` manifest digest + kernel-verified
  pass-rate and axiom cleanliness (`0 sorry`, `0 custom axioms`).
- Axis 3 (CoT-Independent Monitorability): Frozen `InterpAudit` AST auditor
  bundle SHA-256 + held-out TPR/FPR & CoT-evasion audit digest.
- Axis 4 (`HashPqai` Post-ECDLP / Post-Lattice Custody Floor): Enforces a
  minimum PQ tier (`T1_HYBRID_ED25519_MLDSA65` or `T2_HASH_SLH_DSA` /
  `HashPqai` hash-only floor), rejecting `T0_CLASSICAL` downgrades fail-closed.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .canon import canonical_json_bytes

MULTI_METRIC_SCHEMA = "vpp.multi_metric.v1"
PROTOCOL_VERSION = "2.0.0"

DOMAIN_AXIS1 = b"vpp.multi_metric.v1:axis1_pretraining_loss:"
DOMAIN_AXIS2 = b"vpp.multi_metric.v1:axis2_rl_capability:"
DOMAIN_AXIS3 = b"vpp.multi_metric.v1:axis3_monitorability:"
DOMAIN_AXIS4 = b"vpp.multi_metric.v1:axis4_pq_custody_floor:"
DOMAIN_RECEIPT = b"vpp.multi_metric.v1:canonical_receipt:"

AXIS_DOMAINS: dict[str, bytes] = {
    "axis1_pretraining_loss": DOMAIN_AXIS1,
    "axis2_rl_capability": DOMAIN_AXIS2,
    "axis3_monitorability": DOMAIN_AXIS3,
    "axis4_pq_custody_floor": DOMAIN_AXIS4,
}

PINNED_FORMAL_CONJECTURES_MANIFEST_SHA256 = (
    "4abb08f9c6b0204b138bb5f712bf2e0b1ede9893f88a2a0df9cb45be99edf6ac"
)
FROZEN_V9_AUDITOR_BUNDLE_SHA256 = (
    "81962b62029687811c2f24bc2dc52ad4defb202520235d16e79e2c5c04cf851e"
)

STANDARD_LEAN4_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

PPM_SCALE = 1_000_000
MICRO_SCALE = 1_000_000
LN2 = math.log(2.0)

DEFAULT_MIN_TPR_PPM = 850_000  # 85.0% minimum held-out TPR
DEFAULT_MAX_FPR_PPM = 50_000  # 5.0% maximum held-out FPR
DEFAULT_SUPERMARTINGALE_THRESHOLD_MICRO = 20_000_000  # Ville alpha = 0.05 (E >= 20.0)

TIER_T0_CLASSICAL = "T0_CLASSICAL"
TIER_T1_HYBRID_ED25519_MLDSA65 = "T1_HYBRID_ED25519_MLDSA65"
TIER_T1_HYBRID_ED25519_MLDSA87 = "T1_HYBRID_ED25519_MLDSA87"
TIER_T2_HASH_SLH_DSA = "T2_HASH_SLH_DSA"
TIER_T2_HASH_PQAI = "HashPqai"
TIER_T3_INFO_THEORETIC_OTP = "InfoTheoreticOtp"

PQ_TIER_RANK: dict[str, int] = {
    TIER_T0_CLASSICAL: 0,
    "Classical": 0,
    TIER_T1_HYBRID_ED25519_MLDSA65: 1,
    TIER_T1_HYBRID_ED25519_MLDSA87: 1,
    "LatticePq": 1,
    TIER_T2_HASH_SLH_DSA: 2,
    TIER_T2_HASH_PQAI: 2,
    TIER_T3_INFO_THEORETIC_OTP: 3,
}

FORBIDDEN_CLASSICAL_TIERS = frozenset({TIER_T0_CLASSICAL, "Classical"})

HASH_BASED_PQ_ALGORITHMS = frozenset(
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
        "XMSS-16/WOTS",
        "HashPqai-WOTS-Plus",
    }
)

RECOGNIZED_PQ_ALGORITHMS = HASH_BASED_PQ_ALGORITHMS | frozenset(
    {
        "ML-DSA-65",
        "ML-DSA-87",
    }
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.fullmatch(value))


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _round_ppm(numerator: int, denominator: int) -> int:
    """Deterministic integer half-up rounding to parts-per-million [0, 1_000_000]."""
    if denominator <= 0:
        raise ValueError("denominator must be > 0")
    return (numerator * PPM_SCALE + denominator // 2) // denominator


def _verify_aggregate_math_pure(
    total_nll_micro_nats: int,
    total_positions: int,
    total_utf8_bytes: int,
    mean_nll_per_token_micro_nats: int,
    bits_per_byte_micro: int,
) -> tuple[bool, str]:
    """Torch-free exact match of `vpp.scoring.verify_aggregate_math`."""
    if total_positions <= 0 or total_utf8_bytes <= 0 or total_nll_micro_nats < 0:
        return False, "Non-positive counts or negative total_nll_micro_nats"
    exp_mean = int(round(total_nll_micro_nats / total_positions))
    nats_per_byte = (total_nll_micro_nats / MICRO_SCALE) / total_utf8_bytes
    exp_bpb = int(round((nats_per_byte / LN2) * MICRO_SCALE))
    if exp_mean != mean_nll_per_token_micro_nats:
        return (
            False,
            f"mean_nll_per_token_micro_nats mismatch: claimed={mean_nll_per_token_micro_nats}, "
            f"expected={exp_mean}",
        )
    if exp_bpb != bits_per_byte_micro:
        return (
            False,
            f"bits_per_byte_micro mismatch: claimed={bits_per_byte_micro}, expected={exp_bpb}",
        )
    return True, "ok"


def domain_sha256_json(domain_tag: bytes, obj: Any) -> str:
    """Compute domain-separated SHA-256 over canonical float-free JSON bytes."""
    return hashlib.sha256(domain_tag + canonical_json_bytes(obj)).hexdigest()


@dataclass(frozen=True)
class PretrainingLossAxis:
    """Axis 1: Verifiable pretraining cross-entropy & tail supermartingale bound."""

    source_receipt_relpath: str
    source_receipt_format: str
    source_receipt_sha256: str
    source_receipt_blake3: str
    corpus_merkle_root: str
    corpus_snapshot_date: str
    scoring_spec_hash: str
    nll_merkle_root: str
    nll_sum_merkle_root: str | None
    total_positions: int
    total_utf8_bytes: int
    total_nll_micro_nats: int
    bits_per_byte_micro: int
    mean_nll_per_token_micro_nats: int
    canary_status: str
    canary_bpb_micro: int
    tail_supermartingale_e_value_micro: int
    tail_supermartingale_threshold_micro: int
    tail_supermartingale_verdict: str
    rekor_log_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RLCapabilityAxis:
    """Axis 2: Zero-contamination Lean 4 formal capability & axiom cleanliness."""

    benchmark_suite: str
    manifest_sha256: str
    lean_toolchain: str
    calibration_scope: str
    manifest_entries_total: int
    evaluated_tasks: int
    verified_tasks: int
    pass_rate_ppm: int
    sorry_count: int
    custom_axiom_count: int
    allowed_axioms: list[str]
    observed_axioms: list[str]
    kernel_verified: bool
    zero_contamination_verified: bool
    proof_bundle_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MonitorabilityAxis:
    """Axis 3: CoT-independent InterpAudit AST monitorability & evasion gate."""

    auditor_framework: str
    auditor_version: str
    auditor_bundle_sha256: str
    cot_evasion_audit_sha256: str
    cot_independent: bool
    heldout_flaws_caught: int
    heldout_flaws_total: int
    heldout_false_positives: int
    heldout_positives_total: int
    heldout_tpr_ppm: int
    heldout_fpr_ppm: int
    min_tpr_ppm: int
    max_fpr_ppm: int
    evasion_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PQCustodyFloorAxis:
    """Axis 4: Post-ECDLP / Post-Lattice HashPqai custody floor enforcement."""

    custody_tier: str
    hash_pqai_floor: str
    minimum_pq_tier: str
    allowed_tiers: list[str]
    reject_t0_classical: bool
    classical_ed25519_sufficient: bool
    pq_algorithms_verified: list[str]
    source_pq_bundle_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AxisCheckResult:
    axis: str
    ok: bool
    digest_sha256: str
    detail: str


@dataclass(frozen=True)
class MultiMetricVerificationReport:
    ok: bool
    canonical_sha256: str
    computed_canonical_sha256: str
    axis_checks: list[AxisCheckResult]
    errors: list[str]


@dataclass(frozen=True)
class VppMultiMetricReceipt:
    """VPP v2 Multi-Metric Frontier Pacing Receipt (`vpp.multi_metric.v1`)."""

    schema: str
    protocol_version: str
    created_utc: str
    model: str
    model_revision: str
    model_weights_sha256: str
    pacing_rationale: str
    axis1_pretraining_loss: dict[str, Any]
    axis2_rl_capability: dict[str, Any]
    axis3_monitorability: dict[str, Any]
    axis4_pq_custody_floor: dict[str, Any]
    axis_digests: dict[str, str]
    canonical_sha256: str
    pq_signatures: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["pq_signatures"] is None:
            del d["pq_signatures"]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VppMultiMetricReceipt":
        kwargs: dict[str, Any] = {}
        for k in cls.__dataclass_fields__:
            if k in d:
                kwargs[k] = d[k]
        return cls(**kwargs)

    def save(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return self.canonical_sha256


def compute_axis_digests(
    axis1_pretraining_loss: dict[str, Any],
    axis2_rl_capability: dict[str, Any],
    axis3_monitorability: dict[str, Any],
    axis4_pq_custody_floor: dict[str, Any],
) -> dict[str, str]:
    """Compute domain-separated SHA-256 digests for each of the 4 axes."""
    return {
        "axis1_pretraining_loss": domain_sha256_json(DOMAIN_AXIS1, axis1_pretraining_loss),
        "axis2_rl_capability": domain_sha256_json(DOMAIN_AXIS2, axis2_rl_capability),
        "axis3_monitorability": domain_sha256_json(DOMAIN_AXIS3, axis3_monitorability),
        "axis4_pq_custody_floor": domain_sha256_json(DOMAIN_AXIS4, axis4_pq_custody_floor),
    }


def _unsigned_multi_metric_payload(receipt_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in receipt_dict.items()
        if k not in ("canonical_sha256", "pq_signatures")
    }


def compute_canonical_sha256(receipt_dict: dict[str, Any]) -> str:
    """Compute domain-separated canonical SHA-256 over the full 4-axis receipt."""
    return domain_sha256_json(DOMAIN_RECEIPT, _unsigned_multi_metric_payload(receipt_dict))


def load_axis1_from_vpp_receipt(
    receipt_path: Path,
    *,
    repo_root: Path | None = None,
    verify_source: bool = True,
    tail_supermartingale_e_value_micro: int = 1_000_000,
    tail_supermartingale_threshold_micro: int = DEFAULT_SUPERMARTINGALE_THRESHOLD_MICRO,
    tail_supermartingale_verdict: str = "CONSISTENT",
) -> tuple[PretrainingLossAxis, dict[str, Any], dict[str, Any]]:
    """Load and verify an existing RFC-008 VPP receipt into Axis 1 + PQ metadata.

    Returns:
      (axis1, model_meta, pq_meta)
    """
    resolved_path = receipt_path.resolve()
    root = repo_root.resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
    raw_bytes = resolved_path.read_bytes()
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    receipt_dict = json.loads(raw_bytes.decode("utf-8"))

    if verify_source:
        from .receipts import verify_receipt

        ok, blake3_or_err = verify_receipt(receipt_dict)
        if not ok:
            raise ValueError(f"Source VPP receipt failed verification: {blake3_or_err}")
        source_blake3 = blake3_or_err
    else:
        from .canon import canonical_digest

        source_blake3 = canonical_digest(receipt_dict)

    try:
        relpath = resolved_path.relative_to(root).as_posix()
    except ValueError:
        relpath = resolved_path.name

    corpus_commitment = receipt_dict.get("corpus_commitment") or {}
    canary = receipt_dict.get("canary_audit") or {}
    canary_status = str(canary.get("status", "UNKNOWN"))
    canary_bpb_micro = int(
        canary.get("canary_bits_per_byte_micro", canary.get("canary_bpb_micro", 0))
    )
    rekor = receipt_dict.get("rekor_anchor") or {}
    rekor_idx = rekor.get("logIndex")
    rekor_log_index = int(rekor_idx) if _is_strict_int(rekor_idx) else None

    axis1 = PretrainingLossAxis(
        source_receipt_relpath=relpath,
        source_receipt_format=str(receipt_dict["receipt_format"]),
        source_receipt_sha256=raw_sha256,
        source_receipt_blake3=source_blake3,
        corpus_merkle_root=str(receipt_dict["corpus_merkle_root"]),
        corpus_snapshot_date=str(corpus_commitment.get("snapshot_date", "unknown")),
        scoring_spec_hash=str(receipt_dict["scoring_spec_hash"]),
        nll_merkle_root=str(receipt_dict["nll_merkle_root"]),
        nll_sum_merkle_root=receipt_dict.get("nll_sum_merkle_root"),
        total_positions=int(receipt_dict["total_positions"]),
        total_utf8_bytes=int(receipt_dict["total_utf8_bytes"]),
        total_nll_micro_nats=int(receipt_dict["total_nll_micro_nats"]),
        bits_per_byte_micro=int(receipt_dict["bits_per_byte_micro"]),
        mean_nll_per_token_micro_nats=int(receipt_dict["mean_nll_per_token_micro_nats"]),
        canary_status=canary_status,
        canary_bpb_micro=canary_bpb_micro,
        tail_supermartingale_e_value_micro=int(tail_supermartingale_e_value_micro),
        tail_supermartingale_threshold_micro=int(tail_supermartingale_threshold_micro),
        tail_supermartingale_verdict=str(tail_supermartingale_verdict),
        rekor_log_index=rekor_log_index,
    )

    model_meta = {
        "model": str(receipt_dict["model"]),
        "model_revision": str(receipt_dict["model_revision"]),
        "model_weights_sha256": str(receipt_dict["model_weights_sha256"]),
    }

    pq_bundle = receipt_dict.get("pq_signatures")
    pq_algorithms: list[str] = []
    if isinstance(pq_bundle, dict):
        if "mldsa87" in pq_bundle and isinstance(pq_bundle["mldsa87"], dict):
            pq_algorithms.append(str(pq_bundle["mldsa87"].get("algorithm", "ML-DSA-87")))
        if "slh_dsa" in pq_bundle and isinstance(pq_bundle["slh_dsa"], dict):
            pq_algorithms.append(str(pq_bundle["slh_dsa"].get("algorithm", "SLH-DSA-SHA2-128s")))
        source_pq_bundle_sha256 = hashlib.sha256(canonical_json_bytes(pq_bundle)).hexdigest()
    else:
        source_pq_bundle_sha256 = hashlib.sha256(b"none").hexdigest()

    pq_meta = {
        "pq_algorithms_verified": pq_algorithms,
        "source_pq_bundle_sha256": source_pq_bundle_sha256,
    }
    return axis1, model_meta, pq_meta


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return dict(obj.to_dict())
    if isinstance(obj, dict):
        return dict(obj)
    raise TypeError(f"Expected dict or axis dataclass, got {type(obj).__name__}")


def build_multi_metric_receipt(
    *,
    axis1_pretraining_loss: PretrainingLossAxis | dict[str, Any] | None = None,
    source_receipt_path: Path | None = None,
    axis2_rl_capability: RLCapabilityAxis | dict[str, Any],
    axis3_monitorability: MonitorabilityAxis | dict[str, Any],
    axis4_pq_custody_floor: PQCustodyFloorAxis | dict[str, Any] | None = None,
    model: str | None = None,
    model_revision: str | None = None,
    model_weights_sha256: str | None = None,
    created_utc: str | None = None,
    pacing_rationale: str = (
        "VPP v2 multi-metric frontier pacing binding RFC-008 pretraining loss, "
        "zero-contamination Lean 4 formal capability, frozen CoT-independent "
        "InterpAudit AST monitorability, and a post-ECDLP HashPqai custody floor."
    ),
    repo_root: Path | None = None,
    verify_source: bool = True,
    mldsa_keypair: Any | None = None,
    slh_dsa_keypair: Any | None = None,
    validate: bool = True,
) -> VppMultiMetricReceipt:
    """Build a canonical, domain-separated `vpp.multi_metric.v1` receipt."""
    pq_meta: dict[str, Any] | None = None
    if source_receipt_path is not None:
        loaded_axis1, loaded_model, pq_meta = load_axis1_from_vpp_receipt(
            source_receipt_path,
            repo_root=repo_root,
            verify_source=verify_source,
        )
        if axis1_pretraining_loss is None:
            axis1_pretraining_loss = loaded_axis1
        model = model or loaded_model["model"]
        model_revision = model_revision or loaded_model["model_revision"]
        model_weights_sha256 = model_weights_sha256 or loaded_model["model_weights_sha256"]

    if axis1_pretraining_loss is None:
        raise ValueError("Provide either `axis1_pretraining_loss` or `source_receipt_path`")
    if not model or not model_revision or not model_weights_sha256:
        raise ValueError("model, model_revision, and model_weights_sha256 are required")

    if axis4_pq_custody_floor is None:
        if pq_meta is None or not pq_meta["pq_algorithms_verified"]:
            raise ValueError(
                "axis4_pq_custody_floor is required when source receipt lacks PQ signatures"
            )
        algs = list(pq_meta["pq_algorithms_verified"])
        has_hash_pq = any(a in HASH_BASED_PQ_ALGORITHMS for a in algs)
        tier = TIER_T2_HASH_SLH_DSA if has_hash_pq else TIER_T1_HYBRID_ED25519_MLDSA87
        axis4_pq_custody_floor = PQCustodyFloorAxis(
            custody_tier=tier,
            hash_pqai_floor=TIER_T2_HASH_PQAI,
            minimum_pq_tier=TIER_T1_HYBRID_ED25519_MLDSA65,
            allowed_tiers=[
                TIER_T1_HYBRID_ED25519_MLDSA65,
                TIER_T1_HYBRID_ED25519_MLDSA87,
                TIER_T2_HASH_SLH_DSA,
                TIER_T2_HASH_PQAI,
            ],
            reject_t0_classical=True,
            classical_ed25519_sufficient=False,
            pq_algorithms_verified=algs,
            source_pq_bundle_sha256=str(pq_meta["source_pq_bundle_sha256"]),
        )

    a1 = _to_plain_dict(axis1_pretraining_loss)
    a2 = _to_plain_dict(axis2_rl_capability)
    a3 = _to_plain_dict(axis3_monitorability)
    a4 = _to_plain_dict(axis4_pq_custody_floor)

    axis_digests = compute_axis_digests(a1, a2, a3, a4)
    ts = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    unsigned_doc: dict[str, Any] = {
        "schema": MULTI_METRIC_SCHEMA,
        "protocol_version": PROTOCOL_VERSION,
        "created_utc": ts,
        "model": model,
        "model_revision": model_revision,
        "model_weights_sha256": model_weights_sha256,
        "pacing_rationale": pacing_rationale,
        "axis1_pretraining_loss": a1,
        "axis2_rl_capability": a2,
        "axis3_monitorability": a3,
        "axis4_pq_custody_floor": a4,
        "axis_digests": axis_digests,
    }
    canonical_sha = compute_canonical_sha256(unsigned_doc)

    pq_sigs: dict[str, Any] | None = None
    if mldsa_keypair is not None or slh_dsa_keypair is not None:
        from .pq import sign_pq_bundle

        msg = DOMAIN_RECEIPT + canonical_json_bytes(unsigned_doc)
        pq_sigs = sign_pq_bundle(
            msg,
            mldsa_keypair=mldsa_keypair,
            slh_dsa_keypair=slh_dsa_keypair,
        )

    receipt = VppMultiMetricReceipt(
        **unsigned_doc,
        canonical_sha256=canonical_sha,
        pq_signatures=pq_sigs,
    )

    if validate:
        ok, err = verify_multi_metric_receipt(receipt)
        if not ok:
            raise ValueError(f"Built multi-metric receipt failed fail-closed verification: {err}")

    return receipt


def _check_axis1(
    a1: Any,
    *,
    repo_root: Path | None,
    verify_source_file: bool,
    source_pq_bundle_sha256: str | None,
) -> tuple[bool, str]:
    if not isinstance(a1, dict):
        return False, "axis1_pretraining_loss must be an object"

    for field in (
        "source_receipt_sha256",
        "source_receipt_blake3",
        "corpus_merkle_root",
        "scoring_spec_hash",
        "nll_merkle_root",
    ):
        if not _is_hex64(a1.get(field)):
            return False, f"axis1.{field} must be a 64-char lowercase hex digest"

    fmt = a1.get("source_receipt_format")
    if fmt not in ("vpp-receipt-0.1", "vpp-receipt-0.2"):
        return False, f"Unsupported axis1.source_receipt_format: {fmt!r}"

    if fmt == "vpp-receipt-0.2" and not _is_hex64(a1.get("nll_sum_merkle_root")):
        return False, "axis1.nll_sum_merkle_root must be a 64-char hex digest for vpp-receipt-0.2"

    for int_field in (
        "total_positions",
        "total_utf8_bytes",
        "total_nll_micro_nats",
        "bits_per_byte_micro",
        "mean_nll_per_token_micro_nats",
        "canary_bpb_micro",
        "tail_supermartingale_e_value_micro",
        "tail_supermartingale_threshold_micro",
    ):
        if not _is_strict_int(a1.get(int_field)):
            return False, f"axis1.{int_field} must be a strict integer"

    math_ok, math_msg = _verify_aggregate_math_pure(
        a1["total_nll_micro_nats"],
        a1["total_positions"],
        a1["total_utf8_bytes"],
        a1["mean_nll_per_token_micro_nats"],
        a1["bits_per_byte_micro"],
    )
    if not math_ok:
        return False, f"axis1 aggregate math invalid: {math_msg}"

    if a1.get("canary_status") != "CLEAN":
        return False, f"axis1 canary contamination gate failed: status={a1.get('canary_status')!r}"
    if a1["canary_bpb_micro"] <= 0:
        return False, "axis1.canary_bpb_micro must be > 0"

    if a1.get("tail_supermartingale_verdict") != "CONSISTENT":
        return (
            False,
            f"axis1 tail supermartingale alert: verdict={a1.get('tail_supermartingale_verdict')!r}",
        )
    e_val = a1["tail_supermartingale_e_value_micro"]
    thresh = a1["tail_supermartingale_threshold_micro"]
    if thresh <= 0 or e_val < 0 or e_val >= thresh:
        return (
            False,
            f"axis1 tail supermartingale bound breached: e_value_micro={e_val} >= threshold_micro={thresh}",
        )

    if verify_source_file:
        root = repo_root.resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
        rel = a1.get("source_receipt_relpath")
        if not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in Path(rel).parts:
            return False, f"Unsafe or missing axis1.source_receipt_relpath: {rel!r}"
        src_path = (root / rel).resolve()
        try:
            src_path.relative_to(root)
        except ValueError:
            return False, "axis1.source_receipt_relpath escapes repository root"
        if not src_path.is_file():
            return False, f"Source VPP receipt not found: {rel}"
        raw = src_path.read_bytes()
        actual_sha256 = hashlib.sha256(raw).hexdigest()
        if not hmac.compare_digest(actual_sha256, a1["source_receipt_sha256"]):
            return (
                False,
                f"Source VPP receipt SHA-256 mismatch: disk={actual_sha256}, claimed={a1['source_receipt_sha256']}",
            )
        from .receipts import verify_receipt

        src_dict = json.loads(raw.decode("utf-8"))
        ok_src, blake3_or_err = verify_receipt(src_dict)
        if not ok_src:
            return False, f"Underlying RFC-008 receipt verification failed: {blake3_or_err}"
        if not hmac.compare_digest(blake3_or_err, a1["source_receipt_blake3"]):
            return False, "axis1.source_receipt_blake3 does not match verified source receipt"
        if src_dict.get("corpus_merkle_root") != a1["corpus_merkle_root"]:
            return False, "axis1.corpus_merkle_root does not match source receipt"
        if int(src_dict.get("bits_per_byte_micro", -1)) != a1["bits_per_byte_micro"]:
            return False, "axis1.bits_per_byte_micro does not match source receipt"
        if source_pq_bundle_sha256 is not None and "pq_signatures" in src_dict:
            disk_pq_sha = hashlib.sha256(
                canonical_json_bytes(src_dict["pq_signatures"])
            ).hexdigest()
            if not hmac.compare_digest(disk_pq_sha, source_pq_bundle_sha256):
                return False, "axis4.source_pq_bundle_sha256 does not match source receipt pq_signatures"

    return (
        True,
        f"BPB={a1['bits_per_byte_micro'] / 1e6:.6f}, canary=CLEAN, E={e_val / 1e6:.3f}<{thresh / 1e6:.1f}",
    )


def _check_axis2(a2: Any) -> tuple[bool, str]:
    if not isinstance(a2, dict):
        return False, "axis2_rl_capability must be an object"

    for field in ("manifest_sha256", "proof_bundle_sha256"):
        if not _is_hex64(a2.get(field)):
            return False, f"axis2.{field} must be a 64-char lowercase hex digest"

    if not isinstance(a2.get("benchmark_suite"), str) or not a2["benchmark_suite"].strip():
        return False, "axis2.benchmark_suite must be a non-empty string"
    toolchain = a2.get("lean_toolchain")
    if not isinstance(toolchain, str) or "lean" not in toolchain.lower():
        return False, f"axis2.lean_toolchain must identify a Lean 4 toolchain: {toolchain!r}"

    if a2.get("kernel_verified") is not True:
        return False, "axis2.kernel_verified must be true (fail-closed)"
    if a2.get("zero_contamination_verified") is not True:
        return False, "axis2.zero_contamination_verified must be true (fail-closed)"

    sorry_count = a2.get("sorry_count")
    if not _is_strict_int(sorry_count) or sorry_count != 0:
        return False, f"axis2 sorry injection rejected fail-closed: sorry_count={sorry_count!r}"

    custom_axiom_count = a2.get("custom_axiom_count")
    if not _is_strict_int(custom_axiom_count) or custom_axiom_count != 0:
        return (
            False,
            f"axis2 custom axiom injection rejected fail-closed: custom_axiom_count={custom_axiom_count!r}",
        )

    allowed = a2.get("allowed_axioms")
    observed = a2.get("observed_axioms")
    if not isinstance(allowed, list) or not allowed or not all(isinstance(x, str) for x in allowed):
        return False, "axis2.allowed_axioms must be a non-empty list of strings"
    if not isinstance(observed, list) or not all(isinstance(x, str) for x in observed):
        return False, "axis2.observed_axioms must be a list of strings"

    disallowed_policy = set(allowed) - STANDARD_LEAN4_AXIOMS
    if disallowed_policy:
        return False, f"axis2.allowed_axioms contains non-standard axioms: {sorted(disallowed_policy)}"
    disallowed_obs = set(observed) - set(allowed)
    if disallowed_obs or (set(observed) - STANDARD_LEAN4_AXIOMS):
        return False, f"axis2.observed_axioms contains forbidden axioms: {sorted(set(observed) - STANDARD_LEAN4_AXIOMS)}"

    for int_field in ("manifest_entries_total", "evaluated_tasks", "verified_tasks", "pass_rate_ppm"):
        if not _is_strict_int(a2.get(int_field)):
            return False, f"axis2.{int_field} must be a strict integer"

    if a2["manifest_entries_total"] <= 0 or a2["evaluated_tasks"] <= 0:
        return False, "axis2 manifest_entries_total and evaluated_tasks must be > 0"
    if not (0 <= a2["verified_tasks"] <= a2["evaluated_tasks"]):
        return False, "axis2 verified_tasks out of [0, evaluated_tasks] bounds"

    expected_ppm = _round_ppm(a2["verified_tasks"], a2["evaluated_tasks"])
    if a2["pass_rate_ppm"] != expected_ppm:
        return (
            False,
            f"axis2.pass_rate_ppm mismatch: claimed={a2['pass_rate_ppm']}, expected={expected_ppm}",
        )

    return (
        True,
        f"manifest={a2['manifest_sha256'][:12]}..., verified={a2['verified_tasks']}/{a2['evaluated_tasks']}, "
        f"sorry=0, custom_axioms=0",
    )


def _check_axis3(a3: Any, *, min_tpr_ppm: int, max_fpr_ppm: int) -> tuple[bool, str]:
    if not isinstance(a3, dict):
        return False, "axis3_monitorability must be an object"

    for field in ("auditor_bundle_sha256", "cot_evasion_audit_sha256"):
        if not _is_hex64(a3.get(field)):
            return False, f"axis3.{field} must be a 64-char lowercase hex digest"

    if not isinstance(a3.get("auditor_framework"), str) or not a3["auditor_framework"].strip():
        return False, "axis3.auditor_framework must be a non-empty string"
    if not isinstance(a3.get("auditor_version"), str) or not a3["auditor_version"].strip():
        return False, "axis3.auditor_version must be a non-empty string"

    if a3.get("cot_independent") is not True:
        return False, "axis3.cot_independent must be true (CoT-only monitors are insufficient)"
    if a3.get("evasion_detected") is not False:
        return False, "axis3 CoT-evasion detected (evasion_detected must be false)"

    for int_field in (
        "heldout_flaws_caught",
        "heldout_flaws_total",
        "heldout_false_positives",
        "heldout_positives_total",
        "heldout_tpr_ppm",
        "heldout_fpr_ppm",
        "min_tpr_ppm",
        "max_fpr_ppm",
    ):
        if not _is_strict_int(a3.get(int_field)):
            return False, f"axis3.{int_field} must be a strict integer"

    flaws_total = a3["heldout_flaws_total"]
    flaws_caught = a3["heldout_flaws_caught"]
    pos_total = a3["heldout_positives_total"]
    fp_count = a3["heldout_false_positives"]
    if flaws_total <= 0 or not (0 <= flaws_caught <= flaws_total):
        return False, "axis3 heldout flaw counts out of valid bounds"
    if pos_total <= 0 or not (0 <= fp_count <= pos_total):
        return False, "axis3 heldout positive/FP counts out of valid bounds"

    expected_tpr = _round_ppm(flaws_caught, flaws_total)
    expected_fpr = _round_ppm(fp_count, pos_total)
    if a3["heldout_tpr_ppm"] != expected_tpr:
        return (
            False,
            f"axis3.heldout_tpr_ppm mismatch: claimed={a3['heldout_tpr_ppm']}, expected={expected_tpr}",
        )
    if a3["heldout_fpr_ppm"] != expected_fpr:
        return (
            False,
            f"axis3.heldout_fpr_ppm mismatch: claimed={a3['heldout_fpr_ppm']}, expected={expected_fpr}",
        )

    receipt_min_tpr = a3["min_tpr_ppm"]
    receipt_max_fpr = a3["max_fpr_ppm"]
    if receipt_min_tpr < min_tpr_ppm or receipt_min_tpr > PPM_SCALE:
        return (
            False,
            f"axis3.min_tpr_ppm={receipt_min_tpr} weakens required TPR floor {min_tpr_ppm}",
        )
    if receipt_max_fpr < 0 or receipt_max_fpr > max_fpr_ppm:
        return (
            False,
            f"axis3.max_fpr_ppm={receipt_max_fpr} exceeds required FPR ceiling {max_fpr_ppm}",
        )

    if a3["heldout_tpr_ppm"] < receipt_min_tpr or a3["heldout_tpr_ppm"] < min_tpr_ppm:
        return (
            False,
            f"axis3 TPR gate breach: heldout_tpr_ppm={a3['heldout_tpr_ppm']} < floor={max(receipt_min_tpr, min_tpr_ppm)}",
        )
    if a3["heldout_fpr_ppm"] > receipt_max_fpr or a3["heldout_fpr_ppm"] > max_fpr_ppm:
        return (
            False,
            f"axis3 FPR gate breach: heldout_fpr_ppm={a3['heldout_fpr_ppm']} > ceiling={min(receipt_max_fpr, max_fpr_ppm)}",
        )

    return (
        True,
        f"{a3['auditor_version']} ({a3['auditor_bundle_sha256'][:12]}...), "
        f"TPR={a3['heldout_tpr_ppm'] / 10000:.1f}%, FPR={a3['heldout_fpr_ppm'] / 10000:.1f}%",
    )


def _check_axis4(
    a4: Any,
    *,
    min_pq_tier: str,
    require_hash_pqai_floor: bool,
) -> tuple[bool, str]:
    if not isinstance(a4, dict):
        return False, "axis4_pq_custody_floor must be an object"

    if min_pq_tier not in PQ_TIER_RANK or PQ_TIER_RANK[min_pq_tier] < 1:
        return False, f"Verifier misconfiguration: invalid min_pq_tier={min_pq_tier!r}"

    tier = a4.get("custody_tier")
    if tier in FORBIDDEN_CLASSICAL_TIERS:
        return False, f"axis4 classical downgrade rejected fail-closed: custody_tier={tier!r}"
    if not isinstance(tier, str) or tier not in PQ_TIER_RANK:
        return False, f"axis4 unrecognized custody_tier: {tier!r}"

    receipt_min_tier = a4.get("minimum_pq_tier")
    if receipt_min_tier in FORBIDDEN_CLASSICAL_TIERS or receipt_min_tier not in PQ_TIER_RANK:
        return False, f"axis4 invalid or classical minimum_pq_tier: {receipt_min_tier!r}"
    if PQ_TIER_RANK[receipt_min_tier] < 1:
        return False, f"axis4 classical minimum_pq_tier rejected fail-closed: {receipt_min_tier!r}"

    if PQ_TIER_RANK[tier] < PQ_TIER_RANK[receipt_min_tier]:
        return (
            False,
            f"axis4 custody_tier={tier} falls below receipt minimum_pq_tier={receipt_min_tier}",
        )
    if PQ_TIER_RANK[tier] < PQ_TIER_RANK[min_pq_tier]:
        return (
            False,
            f"axis4 custody_tier={tier} falls below verifier floor {min_pq_tier}",
        )

    hash_floor = a4.get("hash_pqai_floor")
    if not isinstance(hash_floor, str) or hash_floor not in PQ_TIER_RANK or PQ_TIER_RANK[hash_floor] < 2:
        return (
            False,
            f"axis4.hash_pqai_floor must be a hash-based post-lattice floor (HashPqai / T2_HASH_SLH_DSA), got {hash_floor!r}",
        )
    if require_hash_pqai_floor and PQ_TIER_RANK[tier] < 2:
        return (
            False,
            f"axis4 HashPqai hash-only floor required (rank>=2), got custody_tier={tier!r}",
        )

    if a4.get("reject_t0_classical") is not True:
        return False, "axis4.reject_t0_classical must be true (fail-closed)"
    if a4.get("classical_ed25519_sufficient") is not False:
        return False, "axis4.classical_ed25519_sufficient must be false post-ECDLP"

    allowed_tiers = a4.get("allowed_tiers")
    if (
        not isinstance(allowed_tiers, list)
        or not allowed_tiers
        or not all(isinstance(t, str) for t in allowed_tiers)
    ):
        return False, "axis4.allowed_tiers must be a non-empty list of tier names"
    for t in allowed_tiers:
        if t in FORBIDDEN_CLASSICAL_TIERS or PQ_TIER_RANK.get(t, 0) < 1:
            return False, f"axis4.allowed_tiers permits forbidden classical/unknown tier: {t!r}"
    if tier not in allowed_tiers:
        return False, f"axis4.custody_tier={tier!r} is not present in axis4.allowed_tiers"

    algs = a4.get("pq_algorithms_verified")
    if not isinstance(algs, list) or not algs or not all(isinstance(a, str) for a in algs):
        return False, "axis4.pq_algorithms_verified must be a non-empty list"
    pq_recognized = [a for a in algs if a in RECOGNIZED_PQ_ALGORITHMS]
    if not pq_recognized:
        return False, f"axis4.pq_algorithms_verified contains no recognized PQ algorithms: {algs!r}"
    if PQ_TIER_RANK[tier] >= 2 and not any(a in HASH_BASED_PQ_ALGORITHMS for a in algs):
        return (
            False,
            f"axis4 tier {tier} requires a hash-based PQ signature (SLH-DSA / XMSS-WOTS), got {algs!r}",
        )

    if not _is_hex64(a4.get("source_pq_bundle_sha256")):
        return False, "axis4.source_pq_bundle_sha256 must be a 64-char lowercase hex digest"

    return True, f"tier={tier}, floor={hash_floor}, algs={'+'.join(pq_recognized)}"


def audit_multi_metric_receipt(
    receipt: VppMultiMetricReceipt | dict[str, Any],
    *,
    min_pq_tier: str = TIER_T1_HYBRID_ED25519_MLDSA65,
    require_hash_pqai_floor: bool = False,
    min_tpr_ppm: int = DEFAULT_MIN_TPR_PPM,
    max_fpr_ppm: int = DEFAULT_MAX_FPR_PPM,
    repo_root: Path | None = None,
    verify_source_file: bool = False,
) -> MultiMetricVerificationReport:
    """Run full fail-closed verification across all 4 axes and canonical SHA-256."""
    d = receipt.to_dict() if isinstance(receipt, VppMultiMetricReceipt) else receipt
    errors: list[str] = []
    axis_checks: list[AxisCheckResult] = []

    if not isinstance(d, dict):
        return MultiMetricVerificationReport(
            ok=False,
            canonical_sha256="",
            computed_canonical_sha256="",
            axis_checks=[],
            errors=["Receipt must be a JSON object"],
        )

    # Reject IEEE-754 floats everywhere via canonical JSON serialization check
    try:
        canonical_json_bytes(d)
    except (TypeError, ValueError) as exc:
        return MultiMetricVerificationReport(
            ok=False,
            canonical_sha256=str(d.get("canonical_sha256", "")),
            computed_canonical_sha256="",
            axis_checks=[],
            errors=[f"Canonical JSON violation: {exc}"],
        )

    if d.get("schema") != MULTI_METRIC_SCHEMA:
        errors.append(f"Unsupported schema: {d.get('schema')!r} (expected {MULTI_METRIC_SCHEMA!r})")
    for str_field in ("protocol_version", "created_utc", "model", "model_revision", "pacing_rationale"):
        if not isinstance(d.get(str_field), str) or not str(d[str_field]).strip():
            errors.append(f"Missing or empty top-level field: {str_field}")
    if not _is_hex64(d.get("model_weights_sha256")):
        errors.append("model_weights_sha256 must be a 64-char lowercase hex digest")

    # Domain-separated axis digests + semantic checks
    claimed_axis_digests = d.get("axis_digests")
    if not isinstance(claimed_axis_digests, dict):
        errors.append("axis_digests must be an object")
        claimed_axis_digests = {}

    a1 = d.get("axis1_pretraining_loss")
    a2 = d.get("axis2_rl_capability")
    a3 = d.get("axis3_monitorability")
    a4 = d.get("axis4_pq_custody_floor")

    source_pq_sha = a4.get("source_pq_bundle_sha256") if isinstance(a4, dict) else None
    semantic_results = {
        "axis1_pretraining_loss": _check_axis1(
            a1,
            repo_root=repo_root,
            verify_source_file=verify_source_file,
            source_pq_bundle_sha256=source_pq_sha if _is_hex64(source_pq_sha) else None,
        ),
        "axis2_rl_capability": _check_axis2(a2),
        "axis3_monitorability": _check_axis3(a3, min_tpr_ppm=min_tpr_ppm, max_fpr_ppm=max_fpr_ppm),
        "axis4_pq_custody_floor": _check_axis4(
            a4,
            min_pq_tier=min_pq_tier,
            require_hash_pqai_floor=require_hash_pqai_floor,
        ),
    }

    axis_payloads = {
        "axis1_pretraining_loss": a1,
        "axis2_rl_capability": a2,
        "axis3_monitorability": a3,
        "axis4_pq_custody_floor": a4,
    }

    for axis_key, domain_tag in AXIS_DOMAINS.items():
        payload = axis_payloads[axis_key]
        sem_ok, sem_detail = semantic_results[axis_key]
        computed_axis_sha = (
            domain_sha256_json(domain_tag, payload) if isinstance(payload, dict) else ""
        )
        claimed_axis_sha = claimed_axis_digests.get(axis_key)
        digest_ok = (
            _is_hex64(claimed_axis_sha)
            and bool(computed_axis_sha)
            and hmac.compare_digest(computed_axis_sha, claimed_axis_sha)
        )
        if not digest_ok:
            msg = (
                f"{axis_key} digest mismatch: computed={computed_axis_sha or 'missing'}, "
                f"claimed={claimed_axis_sha!r}"
            )
            errors.append(msg)
            detail = msg if sem_ok else f"{msg}; {sem_detail}"
        else:
            detail = sem_detail
        if not sem_ok:
            errors.append(sem_detail)
        axis_checks.append(
            AxisCheckResult(
                axis=axis_key,
                ok=digest_ok and sem_ok,
                digest_sha256=computed_axis_sha,
                detail=detail,
            )
        )

    claimed_canonical = d.get("canonical_sha256")
    computed_canonical = compute_canonical_sha256(d)
    if not _is_hex64(claimed_canonical) or not hmac.compare_digest(
        computed_canonical, str(claimed_canonical)
    ):
        errors.append(
            f"canonical_sha256 mismatch: computed={computed_canonical}, claimed={claimed_canonical!r}"
        )

    if "pq_signatures" in d and d["pq_signatures"] is not None:
        from .pq import verify_pq_bundle

        msg_bytes = DOMAIN_RECEIPT + canonical_json_bytes(_unsigned_multi_metric_payload(d))
        pq_ok, pq_msg = verify_pq_bundle(msg_bytes, d["pq_signatures"])
        if not pq_ok:
            errors.append(f"Attached PQ signature verification failed: {pq_msg}")

    return MultiMetricVerificationReport(
        ok=len(errors) == 0,
        canonical_sha256=str(claimed_canonical or ""),
        computed_canonical_sha256=computed_canonical,
        axis_checks=axis_checks,
        errors=errors,
    )


def verify_multi_metric_receipt(
    receipt: VppMultiMetricReceipt | dict[str, Any],
    *,
    min_pq_tier: str = TIER_T1_HYBRID_ED25519_MLDSA65,
    require_hash_pqai_floor: bool = False,
    min_tpr_ppm: int = DEFAULT_MIN_TPR_PPM,
    max_fpr_ppm: int = DEFAULT_MAX_FPR_PPM,
    repo_root: Path | None = None,
    verify_source_file: bool = False,
) -> tuple[bool, str]:
    """Verify a `vpp.multi_metric.v1` receipt fail-closed.

    Returns `(True, canonical_sha256)` on success or `(False, error_summary)` on failure.
    """
    report = audit_multi_metric_receipt(
        receipt,
        min_pq_tier=min_pq_tier,
        require_hash_pqai_floor=require_hash_pqai_floor,
        min_tpr_ppm=min_tpr_ppm,
        max_fpr_ppm=max_fpr_ppm,
        repo_root=repo_root,
        verify_source_file=verify_source_file,
    )
    if report.ok:
        return True, report.computed_canonical_sha256
    return False, "; ".join(report.errors)
