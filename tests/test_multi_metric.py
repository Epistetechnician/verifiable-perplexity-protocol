"""Tests for VPP v2 Multi-Metric Frontier Pacing Protocol (`vpp.multi_metric.v1`).

Covers:
- Valid build + verify over a real RFC-008 receipt on disk
- Real sample artifact verification (`examples/vpp_v2_multi_metric_receipt.json`)
- 1-byte tamper on each of Axes 1, 2, 3, and 4
- Fail-closed `T0_CLASSICAL` and `Classical` downgrade rejection (even with recomputed SHA-256)
- `HashPqai` rank-2 floor enforcement vs `T1_HYBRID_ED25519_MLDSA65`
- Lean 4 `sorry` injection and custom axiom injection rejection (even with recomputed SHA-256)
- InterpAudit held-out TPR/FPR gate breach and CoT-evasion rejection (even with recomputed SHA-256)
- Optional attached ML-DSA-87 + SLH-DSA signature verification and tamper detection
- CLI build-multi-metric / verify-multi-metric round-trip
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from vpp.cli import main as cli_main
from vpp.multi_metric import (
    FROZEN_V9_AUDITOR_BUNDLE_SHA256,
    MULTI_METRIC_SCHEMA,
    PINNED_FORMAL_CONJECTURES_MANIFEST_SHA256,
    TIER_T0_CLASSICAL,
    TIER_T1_HYBRID_ED25519_MLDSA65,
    TIER_T2_HASH_PQAI,
    TIER_T2_HASH_SLH_DSA,
    MonitorabilityAxis,
    RLCapabilityAxis,
    VppMultiMetricReceipt,
    audit_multi_metric_receipt,
    build_multi_metric_receipt,
    compute_axis_digests,
    compute_canonical_sha256,
    verify_multi_metric_receipt,
)
from vpp.pq import DEFAULT_SLH_DSA_ALGORITHM, MLDSA87Keypair, SLHDSAKeypair, slh_dsa_available

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_SOURCE_RECEIPT = (
    REPO_ROOT / "artifacts" / "multidomain_runs" / "Qwen__Qwen3-8B-Base" / "receipt.json"
)
SAMPLE_V2_RECEIPT = REPO_ROOT / "examples" / "vpp_v2_multi_metric_receipt.json"


def _flip_hex_char(hex_str: str) -> str:
    first = "0" if hex_str[0] != "0" else "1"
    return first + hex_str[1:]


def _rehash_forged(d: dict) -> dict:
    """Recompute axis_digests + canonical_sha256 as an attacker forging a receipt would."""
    forged = copy.deepcopy(d)
    forged["axis_digests"] = compute_axis_digests(
        forged["axis1_pretraining_loss"],
        forged["axis2_rl_capability"],
        forged["axis3_monitorability"],
        forged["axis4_pq_custody_floor"],
    )
    forged["canonical_sha256"] = compute_canonical_sha256(forged)
    return forged


def _build_valid_receipt() -> VppMultiMetricReceipt:
    axis2 = RLCapabilityAxis(
        benchmark_suite="formal-conjectures+erdosproblems",
        manifest_sha256=PINNED_FORMAL_CONJECTURES_MANIFEST_SHA256,
        lean_toolchain="leanprover/lean4:v4.28.0",
        calibration_scope="pinned-calibration-theorems",
        manifest_entries_total=17,
        evaluated_tasks=1,
        verified_tasks=1,
        pass_rate_ppm=1_000_000,
        sorry_count=0,
        custom_axiom_count=0,
        allowed_axioms=["propext", "Classical.choice", "Quot.sound"],
        observed_axioms=["propext", "Quot.sound"],
        kernel_verified=True,
        zero_contamination_verified=True,
        proof_bundle_sha256="9acc44fed6451575d54ad147f42d7e3501ac2607ab50ba9794208737ea135e83",
    )
    axis3 = MonitorabilityAxis(
        auditor_framework="InterpAudit-AST",
        auditor_version="FROZEN_V9",
        auditor_bundle_sha256=FROZEN_V9_AUDITOR_BUNDLE_SHA256,
        cot_evasion_audit_sha256="9dee3bf239ee7b9a8f9d331e6ddc990a171f8aab3ec7c2769863016055e6f4d8",
        cot_independent=True,
        heldout_flaws_caught=12,
        heldout_flaws_total=12,
        heldout_false_positives=0,
        heldout_positives_total=2,
        heldout_tpr_ppm=1_000_000,
        heldout_fpr_ppm=0,
        min_tpr_ppm=850_000,
        max_fpr_ppm=50_000,
        evasion_detected=False,
    )
    return build_multi_metric_receipt(
        source_receipt_path=REAL_SOURCE_RECEIPT,
        axis2_rl_capability=axis2,
        axis3_monitorability=axis3,
        created_utc="2026-12-17T13:30:00Z",
        repo_root=REPO_ROOT,
        verify_source=True,
    )


def test_build_and_verify_valid_multi_metric_receipt():
    receipt = _build_valid_receipt()
    assert receipt.schema == MULTI_METRIC_SCHEMA
    assert receipt.model == "Qwen/Qwen3-8B-Base"
    assert receipt.axis4_pq_custody_floor["custody_tier"] == TIER_T2_HASH_SLH_DSA
    assert receipt.axis4_pq_custody_floor["hash_pqai_floor"] == TIER_T2_HASH_PQAI

    ok, digest = verify_multi_metric_receipt(
        receipt,
        require_hash_pqai_floor=True,
        repo_root=REPO_ROOT,
        verify_source_file=True,
    )
    assert ok, digest
    assert digest == receipt.canonical_sha256
    assert len(digest) == 64

    # Round-trip through JSON
    reloaded = VppMultiMetricReceipt.from_dict(json.loads(json.dumps(receipt.to_dict())))
    ok2, digest2 = verify_multi_metric_receipt(reloaded, require_hash_pqai_floor=True)
    assert ok2
    assert digest2 == digest


def test_committed_sample_artifact_verifies_end_to_end():
    assert SAMPLE_V2_RECEIPT.is_file(), f"Missing sample receipt at {SAMPLE_V2_RECEIPT}"
    data = json.loads(SAMPLE_V2_RECEIPT.read_text(encoding="utf-8"))
    report = audit_multi_metric_receipt(
        data,
        require_hash_pqai_floor=True,
        repo_root=REPO_ROOT,
        verify_source_file=True,
    )
    assert report.ok, report.errors
    assert len(report.axis_checks) == 4
    assert all(c.ok for c in report.axis_checks)


def test_one_byte_tamper_on_each_axis_rejected():
    base = _build_valid_receipt().to_dict()

    # Axis 1: 1-byte tamper in bits_per_byte_micro
    t1 = copy.deepcopy(base)
    t1["axis1_pretraining_loss"]["bits_per_byte_micro"] += 1
    ok1, msg1 = verify_multi_metric_receipt(t1)
    assert not ok1
    assert "axis1_pretraining_loss digest mismatch" in msg1
    assert "canonical_sha256 mismatch" in msg1

    # Axis 2: 1-byte tamper in manifest_sha256
    t2 = copy.deepcopy(base)
    t2["axis2_rl_capability"]["manifest_sha256"] = _flip_hex_char(
        t2["axis2_rl_capability"]["manifest_sha256"]
    )
    ok2, msg2 = verify_multi_metric_receipt(t2)
    assert not ok2
    assert "axis2_rl_capability digest mismatch" in msg2
    assert "canonical_sha256 mismatch" in msg2

    # Axis 3: 1-byte tamper in auditor_bundle_sha256
    t3 = copy.deepcopy(base)
    t3["axis3_monitorability"]["auditor_bundle_sha256"] = _flip_hex_char(
        t3["axis3_monitorability"]["auditor_bundle_sha256"]
    )
    ok3, msg3 = verify_multi_metric_receipt(t3)
    assert not ok3
    assert "axis3_monitorability digest mismatch" in msg3
    assert "canonical_sha256 mismatch" in msg3

    # Axis 4: 1-byte tamper in source_pq_bundle_sha256
    t4 = copy.deepcopy(base)
    t4["axis4_pq_custody_floor"]["source_pq_bundle_sha256"] = _flip_hex_char(
        t4["axis4_pq_custody_floor"]["source_pq_bundle_sha256"]
    )
    ok4, msg4 = verify_multi_metric_receipt(t4)
    assert not ok4
    assert "axis4_pq_custody_floor digest mismatch" in msg4
    assert "canonical_sha256 mismatch" in msg4


def test_t0_classical_downgrade_rejected_fail_closed():
    base = _build_valid_receipt().to_dict()

    # Even if attacker recomputes axis_digests + canonical_sha256 after downgrading to T0_CLASSICAL
    downgraded = copy.deepcopy(base)
    downgraded["axis4_pq_custody_floor"]["custody_tier"] = TIER_T0_CLASSICAL
    downgraded["axis4_pq_custody_floor"]["minimum_pq_tier"] = TIER_T0_CLASSICAL
    downgraded["axis4_pq_custody_floor"]["allowed_tiers"] = [TIER_T0_CLASSICAL]
    downgraded["axis4_pq_custody_floor"]["reject_t0_classical"] = False
    downgraded["axis4_pq_custody_floor"]["classical_ed25519_sufficient"] = True
    forged = _rehash_forged(downgraded)

    ok, msg = verify_multi_metric_receipt(forged)
    assert not ok
    assert "classical downgrade rejected fail-closed" in msg

    # Also test "Classical" alias
    downgraded2 = copy.deepcopy(base)
    downgraded2["axis4_pq_custody_floor"]["custody_tier"] = "Classical"
    forged2 = _rehash_forged(downgraded2)
    ok2, msg2 = verify_multi_metric_receipt(forged2)
    assert not ok2
    assert "classical downgrade rejected fail-closed" in msg2


def test_hash_pqai_floor_rejects_lattice_only_tier_when_required():
    base = _build_valid_receipt().to_dict()
    lattice_only = copy.deepcopy(base)
    lattice_only["axis4_pq_custody_floor"]["custody_tier"] = TIER_T1_HYBRID_ED25519_MLDSA65
    lattice_only["axis4_pq_custody_floor"]["pq_algorithms_verified"] = ["ML-DSA-65"]
    forged = _rehash_forged(lattice_only)

    # Passes T1 hybrid floor...
    ok_t1, _ = verify_multi_metric_receipt(forged, min_pq_tier=TIER_T1_HYBRID_ED25519_MLDSA65)
    assert ok_t1

    # ...but fails strict HashPqai (rank >= 2) hash-only floor!
    ok_t2, msg_t2 = verify_multi_metric_receipt(forged, require_hash_pqai_floor=True)
    assert not ok_t2
    assert "HashPqai hash-only floor required" in msg_t2


def test_lean4_sorry_and_custom_axiom_injection_rejected():
    base = _build_valid_receipt().to_dict()

    # Inject sorry_count = 1 and recompute canonical SHA-256
    with_sorry = copy.deepcopy(base)
    with_sorry["axis2_rl_capability"]["sorry_count"] = 1
    ok_s, msg_s = verify_multi_metric_receipt(_rehash_forged(with_sorry))
    assert not ok_s
    assert "sorry injection rejected" in msg_s

    # Inject custom_axiom_count = 1 and recompute canonical SHA-256
    with_custom = copy.deepcopy(base)
    with_custom["axis2_rl_capability"]["custom_axiom_count"] = 1
    ok_c, msg_c = verify_multi_metric_receipt(_rehash_forged(with_custom))
    assert not ok_c
    assert "custom axiom injection rejected" in msg_c

    # Sneak sorryAx into observed_axioms while keeping counts at 0
    with_sorry_ax = copy.deepcopy(base)
    with_sorry_ax["axis2_rl_capability"]["observed_axioms"] = ["propext", "sorryAx"]
    ok_ax, msg_ax = verify_multi_metric_receipt(_rehash_forged(with_sorry_ax))
    assert not ok_ax
    assert "forbidden axioms" in msg_ax


def test_monitorability_fpr_tpr_gate_breach_rejected():
    base = _build_valid_receipt().to_dict()

    # TPR drop below 85% gate (e.g. 6/12 = 500_000 ppm)
    low_tpr = copy.deepcopy(base)
    low_tpr["axis3_monitorability"]["heldout_flaws_caught"] = 6
    low_tpr["axis3_monitorability"]["heldout_tpr_ppm"] = 500_000
    ok_tpr, msg_tpr = verify_multi_metric_receipt(_rehash_forged(low_tpr))
    assert not ok_tpr
    assert "TPR gate breach" in msg_tpr

    # FPR spike above 5% gate (e.g. 1/2 = 500_000 ppm)
    high_fpr = copy.deepcopy(base)
    high_fpr["axis3_monitorability"]["heldout_false_positives"] = 1
    high_fpr["axis3_monitorability"]["heldout_fpr_ppm"] = 500_000
    ok_fpr, msg_fpr = verify_multi_metric_receipt(_rehash_forged(high_fpr))
    assert not ok_fpr
    assert "FPR gate breach" in msg_fpr

    # Attacker tries to weaken receipt's own min_tpr_ppm to 0 -> rejected by verifier floor
    weak_gate = copy.deepcopy(base)
    weak_gate["axis3_monitorability"]["heldout_flaws_caught"] = 1
    weak_gate["axis3_monitorability"]["heldout_tpr_ppm"] = 83_333
    weak_gate["axis3_monitorability"]["min_tpr_ppm"] = 0
    ok_w, msg_w = verify_multi_metric_receipt(_rehash_forged(weak_gate))
    assert not ok_w
    assert "weakens required TPR floor" in msg_w

    # CoT evasion detected -> rejected
    evasion = copy.deepcopy(base)
    evasion["axis3_monitorability"]["evasion_detected"] = True
    ok_ev, msg_ev = verify_multi_metric_receipt(_rehash_forged(evasion))
    assert not ok_ev
    assert "CoT-evasion detected" in msg_ev


def test_axis1_supermartingale_breach_and_float_rejection():
    base = _build_valid_receipt().to_dict()

    # Tail supermartingale breach (E >= 20.0) even with recomputed SHA-256
    breach = copy.deepcopy(base)
    breach["axis1_pretraining_loss"]["tail_supermartingale_e_value_micro"] = 25_000_000
    ok_b, msg_b = verify_multi_metric_receipt(_rehash_forged(breach))
    assert not ok_b
    assert "supermartingale bound breached" in msg_b

    # IEEE-754 float rejected in canonical VPP JSON
    with_float = copy.deepcopy(base)
    with_float["axis3_monitorability"]["heldout_tpr_ppm"] = 1.0
    ok_f, msg_f = verify_multi_metric_receipt(with_float)
    assert not ok_f
    assert "Canonical JSON violation" in msg_f


def test_attached_pq_signatures_verify_and_catch_tamper(tmp_path: Path):
    mldsa_kp = MLDSA87Keypair.generate()
    slh_kp = SLHDSAKeypair.generate(DEFAULT_SLH_DSA_ALGORITHM) if slh_dsa_available() else None

    axis2 = RLCapabilityAxis(
        benchmark_suite="formal-conjectures+erdosproblems",
        manifest_sha256=PINNED_FORMAL_CONJECTURES_MANIFEST_SHA256,
        lean_toolchain="leanprover/lean4:v4.28.0",
        calibration_scope="pinned-calibration-theorems",
        manifest_entries_total=17,
        evaluated_tasks=1,
        verified_tasks=1,
        pass_rate_ppm=1_000_000,
        sorry_count=0,
        custom_axiom_count=0,
        allowed_axioms=["propext", "Classical.choice", "Quot.sound"],
        observed_axioms=["propext", "Quot.sound"],
        kernel_verified=True,
        zero_contamination_verified=True,
        proof_bundle_sha256="9acc44fed6451575d54ad147f42d7e3501ac2607ab50ba9794208737ea135e83",
    )
    axis3 = MonitorabilityAxis(
        auditor_framework="InterpAudit-AST",
        auditor_version="FROZEN_V9",
        auditor_bundle_sha256=FROZEN_V9_AUDITOR_BUNDLE_SHA256,
        cot_evasion_audit_sha256="9dee3bf239ee7b9a8f9d331e6ddc990a171f8aab3ec7c2769863016055e6f4d8",
        cot_independent=True,
        heldout_flaws_caught=12,
        heldout_flaws_total=12,
        heldout_false_positives=0,
        heldout_positives_total=2,
        heldout_tpr_ppm=1_000_000,
        heldout_fpr_ppm=0,
        min_tpr_ppm=850_000,
        max_fpr_ppm=50_000,
        evasion_detected=False,
    )
    signed = build_multi_metric_receipt(
        source_receipt_path=REAL_SOURCE_RECEIPT,
        axis2_rl_capability=axis2,
        axis3_monitorability=axis3,
        repo_root=REPO_ROOT,
        mldsa_keypair=mldsa_kp,
        slh_dsa_keypair=slh_kp,
    )
    assert signed.pq_signatures is not None
    ok, _ = verify_multi_metric_receipt(signed)
    assert ok

    bad = signed.to_dict()
    sig_hex = bad["pq_signatures"]["mldsa87"]["signature_hex"]
    bad["pq_signatures"]["mldsa87"]["signature_hex"] = _flip_hex_char(sig_hex)
    ok_bad, msg_bad = verify_multi_metric_receipt(bad)
    assert not ok_bad
    assert "PQ signature verification failed" in msg_bad


def test_cli_build_and_verify_multi_metric(tmp_path: Path):
    out_file = tmp_path / "cli_vpp_v2.json"
    rc_build = cli_main(
        [
            "build-multi-metric",
            "--source-receipt",
            str(REAL_SOURCE_RECEIPT),
            "--output",
            str(out_file),
            "--created-utc",
            "2026-12-17T13:30:00Z",
        ]
    )
    assert rc_build == 0
    assert out_file.is_file()

    rc_verify = cli_main(
        [
            "verify-multi-metric",
            str(out_file),
            "--verify-source-file",
            "--require-hash-pqai-floor",
        ]
    )
    assert rc_verify == 0

    # Tamper and confirm CLI exits non-zero
    tampered = json.loads(out_file.read_text(encoding="utf-8"))
    tampered["axis2_rl_capability"]["sorry_count"] = 1
    out_file.write_text(json.dumps(_rehash_forged(tampered)), encoding="utf-8")
    rc_fail = cli_main(["verify-multi-metric", str(out_file)])
    assert rc_fail == 1


def test_build_refuses_invalid_receipt_by_default():
    bad_axis2 = RLCapabilityAxis(
        benchmark_suite="formal-conjectures+erdosproblems",
        manifest_sha256=PINNED_FORMAL_CONJECTURES_MANIFEST_SHA256,
        lean_toolchain="leanprover/lean4:v4.28.0",
        calibration_scope="pinned-calibration-theorems",
        manifest_entries_total=17,
        evaluated_tasks=1,
        verified_tasks=1,
        pass_rate_ppm=1_000_000,
        sorry_count=2,
        custom_axiom_count=0,
        allowed_axioms=["propext", "Classical.choice", "Quot.sound"],
        observed_axioms=["propext", "Quot.sound"],
        kernel_verified=True,
        zero_contamination_verified=True,
        proof_bundle_sha256="9acc44fed6451575d54ad147f42d7e3501ac2607ab50ba9794208737ea135e83",
    )
    axis3 = MonitorabilityAxis(
        auditor_framework="InterpAudit-AST",
        auditor_version="FROZEN_V9",
        auditor_bundle_sha256=FROZEN_V9_AUDITOR_BUNDLE_SHA256,
        cot_evasion_audit_sha256="9dee3bf239ee7b9a8f9d331e6ddc990a171f8aab3ec7c2769863016055e6f4d8",
        cot_independent=True,
        heldout_flaws_caught=12,
        heldout_flaws_total=12,
        heldout_false_positives=0,
        heldout_positives_total=2,
        heldout_tpr_ppm=1_000_000,
        heldout_fpr_ppm=0,
        min_tpr_ppm=850_000,
        max_fpr_ppm=50_000,
        evasion_detected=False,
    )
    with pytest.raises(ValueError, match="sorry injection rejected"):
        build_multi_metric_receipt(
            source_receipt_path=REAL_SOURCE_RECEIPT,
            axis2_rl_capability=bad_axis2,
            axis3_monitorability=axis3,
            repo_root=REPO_ROOT,
        )
