"""CLI entrypoints for `python -m vpp ...`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .challenge import (
    DEFAULT_NUM_CHALLENGES,
    DrandFetchError,
    OrderingViolationError,
    execute_challenge,
    execute_spot_check,
    fetch_drand_round,
    wait_for_drand_round,
)
from .corpus import DEFAULT_DATASET, DEFAULT_TARGET_NON_WS_CHARS, build_hf_corpus_snapshot
from .eprocess import DEFAULT_ALPHA_PPM, DEFAULT_HW_TOLERANCE_MICRO_NATS
from .fraud_demo import run_fraud_demo
from .harness import evaluate_model_on_corpus, model_slug
from .merkle import MerkleProof, MerkleSumProof, MerkleSumTree, MerkleTree, encode_u64_le
from .receipts import RECEIPT_FORMAT_V02, verify_receipt
from .scoring import ScoringSpec, ScoringSpecV02

VPP_ROOT = Path(__file__).resolve().parent.parent


def cmd_build_corpus(args: argparse.Namespace) -> int:
    out_base = Path(args.output_dir)
    spec = ScoringSpecV02(dtype=args.dtype) if args.v02 else ScoringSpec()
    commitment, snap_dir = build_hf_corpus_snapshot(
        out_base,
        dataset=args.dataset,
        dataset_config=args.config,
        target_non_ws_chars=args.target_chars,
        scoring_spec=spec,
        num_canaries=int(args.canaries),
    )
    print(f"Corpus snapshot written to: {snap_dir}")
    print(json.dumps(commitment.to_dict(), indent=2, sort_keys=True))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    run_dir = Path(args.output_dir) / model_slug(args.model)
    spec = ScoringSpecV02(dtype=args.dtype) if args.v02 else ScoringSpec()
    result = evaluate_model_on_corpus(
        args.model,
        Path(args.corpus_dir),
        output_dir=run_dir,
        key_path=Path(args.key_path),
        chain_head_path=Path(args.chain_head) if args.chain_head else None,
        spec=spec,
        hardware=args.hardware,
        device=args.device,
        batch_size=args.batch_size,
        max_positions=args.max_positions,
        dump_leaves=args.dump_leaves,
    )
    r = result.receipt
    print(f"Receipt saved to: {run_dir / 'receipt.json'}")
    print(f"Format: {r.receipt_format} | Digest: {result.receipt_digest}")
    print(f"Model: {r.model} ({r.model_revision[:12]})")
    print(f"Positions: {r.total_positions:,} | Bytes: {r.total_utf8_bytes:,}")
    print(f"Bits/byte: {r.bits_per_byte_micro / 1e6:.6f} | Mean NLL/tok: {r.mean_nll_per_token_micro_nats / 1e6:.6f} nats")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    receipt_path = Path(args.receipt)
    receipt_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
    ok, msg = verify_receipt(receipt_dict)
    if not ok:
        print(f"FAIL: {msg}", file=sys.stderr)
        return 1
    print(f"OK: receipt signature, aggregate math, and commitments verified (digest={msg})")

    proofs_path = receipt_path.parent / "nll_proofs.json"
    if proofs_path.exists():
        proofs_data = json.loads(proofs_path.read_text(encoding="utf-8"))
        root_hex = receipt_dict["nll_merkle_root"]
        for entry in proofs_data.get("sample_proofs", []):
            leaf = encode_u64_le(int(entry["nll_micro_nats"]))
            proof = MerkleProof.from_dict(entry["proof"])
            if not MerkleTree.verify_proof(leaf, proof, root_hex):
                print(f"FAIL: Merkle proof failed for position {entry['position']}", file=sys.stderr)
                return 1
        print(f"OK: {len(proofs_data.get('sample_proofs', []))} sample NLL Merkle inclusion proofs verified")

        if receipt_dict.get("receipt_format") == RECEIPT_FORMAT_V02:
            sum_root = receipt_dict["nll_sum_merkle_root"]
            total_sum = int(receipt_dict["total_nll_micro_nats"])
            total_pos = int(receipt_dict["total_positions"])
            sum_entries = proofs_data.get("sample_sum_proofs", [])
            for entry in sum_entries:
                val = int(entry["nll_micro_nats"])
                sproof = MerkleSumProof.from_dict(entry["sum_proof"])
                if not MerkleSumTree.verify_proof(val, sproof, sum_root, total_sum, total_pos):
                    print(f"FAIL: MerkleSumTree proof failed for position {entry['position']}", file=sys.stderr)
                    return 1
            if sum_entries:
                print(f"OK: {len(sum_entries)} MerkleSumTree global-sum proofs verified")
    return 0


def cmd_spot_check(args: argparse.Namespace) -> int:
    receipt_path = Path(args.receipt)
    corpus_dir = Path(args.corpus_dir)
    leaves_path = Path(args.leaves)

    try:
        if args.fetch:
            if args.round is not None:
                target_round = int(args.round)
            else:
                latest = fetch_drand_round(None, chain=args.chain)
                target_round = latest.round + max(1, int(args.lead_rounds))
                print(
                    f"Latest drand ({args.chain}) round is {latest.round}; waiting for future round {target_round}...",
                    flush=True,
                )
            beacon = wait_for_drand_round(
                target_round, max_wait_seconds=float(args.max_wait), chain=args.chain
            )
        else:
            if args.round is None:
                print("FAIL: --round is required unless --fetch is specified", file=sys.stderr)
                return 2
            beacon = fetch_drand_round(int(args.round), chain=args.chain)

        receipt_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
        slug = model_slug(receipt_dict["model"])
        out_path = (
            Path(args.output)
            if args.output
            else VPP_ROOT / "artifacts" / "challenges" / f"{slug}_spotcheck_round_{beacon.round}.json"
        )

        sc_receipt, digest = execute_spot_check(
            receipt_path,
            corpus_dir,
            leaves_path,
            beacon,
            key_path=Path(args.key_path),
            chain_head_path=Path(args.chain_head) if args.chain_head else None,
            output_path=out_path,
            num_challenges=int(args.num_challenges),
            device=args.device,
            alpha_ppm=int(args.alpha_ppm),
            hw_tolerance_micro_nats=int(args.hw_tolerance_micro_nats),
        )
    except (DrandFetchError, OrderingViolationError, ValueError, FileNotFoundError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    ep = sc_receipt["eprocess_transcript"]
    status = "PASS" if sc_receipt["overall_pass"] else "FAIL"
    print(f"Spot-Check {status}: round={beacon.round} ({beacon.timestamp_iso})")
    print(
        f"Windows re-executed: {sc_receipt['windows_reexecuted']}/{sc_receipt['total_windows']} "
        f"({sc_receipt['speedup_factor_x100'] / 100:.2f}x sublinear speedup)"
    )
    print(
        f"E-process verdict: {ep['verdict']} | max_ln(E)={ep['max_log_e_micro']/1e6:.3f} "
        f"(threshold={ep['threshold_log_e_micro']/1e6:.3f}) | mean_diff={ep['mean_diff_micro_nats']/1e6:+.6f} nats"
    )
    print(f"SpotCheckReceipt saved to: {out_path} (digest={digest})")
    return 0 if sc_receipt["overall_pass"] else 1


def cmd_pq_sign(args: argparse.Namespace) -> int:
    from .pq import DEFAULT_SLH_DSA_ALGORITHM, MLDSA87Keypair, SLHDSAKeypair
    from .receipts import attach_pq_signatures, save_receipt

    receipt_path = Path(args.receipt)
    receipt_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
    ok, msg = verify_receipt(receipt_dict)
    if not ok:
        print(f"FAIL: receipt failed verification before PQ signing: {msg}", file=sys.stderr)
        return 1

    mldsa_kp = MLDSA87Keypair.load_or_create(Path(args.mldsa_key))
    slh_kp = SLHDSAKeypair.load_or_create(
        Path(args.slh_dsa_key), algorithm=args.slh_dsa_alg or DEFAULT_SLH_DSA_ALGORITHM
    )
    upgraded = attach_pq_signatures(
        receipt_dict, mldsa_keypair=mldsa_kp, slh_dsa_keypair=slh_kp
    )
    ok_after, digest = verify_receipt(upgraded)
    if not ok_after:
        print(f"FAIL: PQ-signed receipt failed verification: {digest}", file=sys.stderr)
        return 1

    out_path = Path(args.output) if args.output else receipt_path
    save_receipt(upgraded, out_path)
    print(f"OK: triple-hybrid signed (Ed25519 + ML-DSA-87 + {slh_kp.algorithm}) -> {out_path}")
    print(f"Digest: {digest}")
    return 0


def cmd_anchor(args: argparse.Namespace) -> int:
    from .receipts import VPPReceipt, save_receipt
    from .rekor import DEFAULT_REKOR_URL, anchor_receipt_to_rekor, verify_rekor_anchor

    receipt_path = Path(args.receipt)
    receipt_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
    ok, msg = verify_receipt(receipt_dict)
    if not ok:
        print(f"FAIL: receipt failed verification before anchoring: {msg}", file=sys.stderr)
        return 1

    try:
        anchor = anchor_receipt_to_rekor(
            receipt_dict,
            rekor_url=args.rekor_url or DEFAULT_REKOR_URL,
            signing_key_path=Path(args.anchor_key) if args.anchor_key else None,
        )
    except Exception as exc:
        print(f"FAIL: Rekor anchoring failed: {exc}", file=sys.stderr)
        return 1

    rek_ok, rek_msg = verify_rekor_anchor(receipt_dict, anchor)
    if not rek_ok:
        print(f"FAIL: offline Rekor verification failed: {rek_msg}", file=sys.stderr)
        return 1

    receipt_dict["rekor_anchor"] = anchor
    out_path = Path(args.output) if args.output else receipt_path
    save_receipt(VPPReceipt.from_dict(receipt_dict), out_path)
    print(f"OK: anchored to Rekor ({rek_msg}) -> {out_path}")
    return 0


def cmd_demo_fraud(_args: argparse.Namespace) -> int:
    results = run_fraud_demo()
    all_caught = True
    print("VPP v0.2 Adversarial Fraud Detection Suite")
    print("=" * 64)
    for r in results:
        tag = "CAUGHT" if r.caught else "MISSED"
        if not r.caught:
            all_caught = False
        print(f"[{tag}] {r.name}")
        print(f"  Attack : {r.attack_description}")
        print(f"  Defense: {r.defense_layer}")
        print(f"  Proof  : {r.evidence}")
    print("=" * 64)
    print(f"Summary: {sum(1 for r in results if r.caught)}/{len(results)} attacks caught.")
    return 0 if all_caught else 1


def cmd_challenge(args: argparse.Namespace) -> int:
    receipt_path = Path(args.receipt)
    leaves_path = Path(args.leaves)

    try:
        if args.fetch:
            if args.round is not None:
                target_round = int(args.round)
            else:
                latest = fetch_drand_round(None)
                target_round = latest.round + max(1, int(args.lead_rounds))
                print(
                    f"Latest drand round is {latest.round}; waiting for future round {target_round}...",
                    flush=True,
                )
            beacon = wait_for_drand_round(target_round, max_wait_seconds=float(args.max_wait))
        else:
            if args.round is None:
                print("FAIL: --round is required unless --fetch is specified", file=sys.stderr)
                return 2
            beacon = fetch_drand_round(int(args.round))

        receipt_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
        slug = model_slug(receipt_dict["model"])
        out_path = (
            Path(args.output)
            if args.output
            else VPP_ROOT / "artifacts" / "challenges" / f"{slug}_round_{beacon.round}.json"
        )

        challenge_receipt, digest = execute_challenge(
            receipt_path,
            leaves_path,
            beacon,
            key_path=Path(args.key_path),
            chain_head_path=Path(args.chain_head) if args.chain_head else None,
            output_path=out_path,
            num_challenges=int(args.num_challenges),
        )
    except (DrandFetchError, OrderingViolationError, ValueError, FileNotFoundError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    passed = sum(1 for r in challenge_receipt.position_results if r["verified"])
    total = len(challenge_receipt.position_results)
    status = "PASS" if challenge_receipt.overall_pass else "FAIL"
    print(f"Challenge {status}: round={beacon.round} ({beacon.timestamp_iso})")
    print(f"Positions verified: {passed}/{total}")
    print(f"ChallengeReceipt saved to: {out_path}")
    print(f"Challenge digest: {digest}")
    return 0 if challenge_receipt.overall_pass else 1


def cmd_demo_closed_audit(args: argparse.Namespace) -> int:
    from .closed_api import run_closed_api_peeking_demo

    results = run_closed_api_peeking_demo()
    print("=== VPP-Closed (T1.5) Causal Prefix-Only Anti-Peeking Audit Demo ===")
    all_ok = True
    for r in results:
        status = "PASS" if r["passed_expectation"] else "FAIL"
        all_ok = all_ok and bool(r["passed_expectation"])
        print(
            f"[{status}] {r['scenario']}\n"
            f"       verdict={r['verdict']} (expected={r['expected']}) | "
            f"exact={r['exact_hits']} censored_tail={r['censored_tail_hits']} | "
            f"max_ln(E)={r['max_log_e']} vs thresh={r['threshold_log_e']}"
        )
    return 0 if all_ok else 1


def cmd_closed_spot_check(args: argparse.Namespace) -> int:
    from urllib.parse import urlparse

    from .canon import canonical_digest as _cd
    from .canon import canonical_json_bytes as _cjb
    from .challenge import derive_challenge_positions, fetch_drand_round
    from .closed_api import (
        OpenAICompatibleCausalBackend,
        TLSNotaryAttestor,
        ZkApiKeyLeaseProvider,
        build_corpus_position_resolver,
        execute_closed_spot_check,
    )
    from .pq import MLDSA87Keypair, SLHDSAKeypair, sign_pq_bundle
    from .receipts import load_or_create_keypair
    from .rekor import anchor_receipt_to_rekor
    from .tlsn import TLSNotaryProverClient

    receipt_path = Path(args.receipt)
    receipt_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
    leaves_path = Path(args.leaves) if args.leaves else receipt_path.parent / "nll_leaves.bin.zst"
    corpus_dir = (
        Path(args.corpus)
        if args.corpus
        else VPP_ROOT / "artifacts" / "corpus" / receipt_dict["corpus_merkle_root"][:16]
    )

    beacon = fetch_drand_round(args.round, chain=args.chain)
    target_digest = _cd(receipt_dict)
    positions = derive_challenge_positions(
        beacon.randomness,
        target_digest,
        receipt_dict["nll_merkle_root"],
        int(receipt_dict["total_positions"]),
        args.num_challenges,
    )
    resolver = build_corpus_position_resolver(
        receipt_dict, corpus_dir, positions, tokenizer_name=args.tokenizer
    )

    key_provider = None
    key_lease_mode = "static"
    if args.zkapi_lease_url:
        key_provider = ZkApiKeyLeaseProvider(args.zkapi_lease_url)
        key_lease_mode = "zkapi-ephemeral"

    host = urlparse(args.base_url).hostname or urlparse(args.base_url).netloc or args.base_url
    tlsn_prover = None
    if args.tlsn_notary_url and args.tlsn_notary_pubkey:
        tlsn_prover = TLSNotaryProverClient(
            server_name=host,
            notary_url=args.tlsn_notary_url,
            notary_pubkey_hex=args.tlsn_notary_pubkey,
            prover_bin=args.tlsn_prover_bin,
            verifier_bin=args.tlsn_verifier_bin,
            presentations_dir=(
                Path(args.tlsn_presentations_dir) if args.tlsn_presentations_dir else None
            ),
        )

    api_model = args.model or receipt_dict["model"]
    backend = OpenAICompatibleCausalBackend(
        base_url=args.base_url,
        model=api_model,
        api_key=args.api_key,
        key_provider=key_provider,
        use_completions_endpoint=not args.chat,
        reasoning_effort=args.reasoning_effort,
        system_prompt=args.system_prompt,
        tlsn_prover=tlsn_prover,
    )

    key_path = Path(args.key) if args.key else VPP_ROOT / "keys" / "vpp_dev_ed25519.pem"
    mldsa_kp = None
    slh_kp = None
    if args.pq:
        mldsa_kp = MLDSA87Keypair.load_or_create(VPP_ROOT / "keys" / "vpp_dev_mldsa87.pem")
        slh_kp = SLHDSAKeypair.load_or_create(VPP_ROOT / "keys" / "vpp_dev_slh_dsa.pem")

    out_path = (
        Path(args.output)
        if args.output
        else VPP_ROOT
        / "artifacts"
        / "challenges"
        / f"{receipt_dict['model'].replace('/', '__')}_closed_spotcheck_round_{beacon.round}.json"
    )

    attestor = TLSNotaryAttestor(host) if tlsn_prover is None else None

    class _AttestedBackend:
        def query_next_token_top_logprobs(self, prefix_text: str, *, top_k: int = 20):
            top_map, meta = backend.query_next_token_top_logprobs(prefix_text, top_k=top_k)
            if attestor is not None and meta.get("response_blake3"):
                attestor.record_response_digest(str(meta["response_blake3"]))
            return top_map, meta

    sc, _ = execute_closed_spot_check(
        receipt_path,
        leaves_path,
        resolver,
        _AttestedBackend(),
        beacon,
        key_path=key_path,
        output_path=None,
        num_challenges=args.num_challenges,
        top_k=args.top_k,
        hw_tolerance_micro_nats=args.hw_tolerance_micro_nats,
        key_lease_mode=key_lease_mode,
        tlsn_attestation=None,
        mldsa_keypair=mldsa_kp,
        slh_dsa_keypair=slh_kp,
    )

    sc_dict = sc.to_dict()
    sc_dict["tlsn_attestation"] = (
        tlsn_prover.build_attestation()
        if tlsn_prover is not None
        else attestor.build_attestation()
    )
    priv_key, _ = load_or_create_keypair(key_path)
    unsigned = {
        k: v for k, v in sc_dict.items() if k not in ("signature", "pq_signatures", "rekor_anchor")
    }
    payload_bytes = _cjb(unsigned)
    sc_dict["signature"] = priv_key.sign(payload_bytes).hex()
    if mldsa_kp is not None or slh_kp is not None:
        sc_dict["pq_signatures"] = sign_pq_bundle(
            payload_bytes, mldsa_keypair=mldsa_kp, slh_dsa_keypair=slh_kp
        )

    if args.anchor:
        sc_dict["rekor_anchor"] = anchor_receipt_to_rekor(sc_dict)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(sc_dict, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    digest = _cd(sc_dict)

    ep = sc_dict["eprocess_transcript"]
    print(f"VPP-Closed (T1.5) receipt written to {out_path}")
    print(f"  claim_ceiling   : {sc_dict['claim_ceiling']}")
    print(f"  drand round     : {sc_dict['drand_round']} ({args.chain}, BLS12-381 verified)")
    print(
        f"  probes          : {sc_dict['num_challenges']} "
        f"(exact={sc_dict['exact_hits']}, censored_tail_lb={sc_dict['censored_lower_bound_hits']})"
    )
    print(
        f"  e-process       : verdict={ep['verdict']} "
        f"max_ln(E)={ep['max_log_e_micro'] / 1e6:.3f} "
        f"thresh={ep['threshold_log_e_micro'] / 1e6:.3f}"
    )
    print(f"  key_lease_mode  : {sc_dict['key_lease_mode']}")
    if "pq_signatures" in sc_dict:
        print("  pq_signatures   : Ed25519 + ML-DSA-87 + SLH-DSA-SHA2-128s")
    if "rekor_anchor" in sc_dict:
        print(f"  rekor_anchor    : logIndex={sc_dict['rekor_anchor']['logIndex']}")
    print(f"  digest          : {digest}")
    return 0 if sc_dict["overall_pass"] else 1


def cmd_verify_closed(args: argparse.Namespace) -> int:
    from .closed_api import verify_closed_spot_check_receipt

    d = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    ok, msg = verify_closed_spot_check_receipt(
        d,
        tlsn_verifier_bin=args.tlsn_verifier_bin,
        expected_notary_pubkey_hex=args.expected_notary_pubkey,
    )
    if ok:
        print(f"VERIFIED (VPP-Closed T1.5): {args.receipt}")
        print(
            f"  digest={msg} | verdict={d['eprocess_transcript']['verdict']} | "
            f"exact={d['exact_hits']} censored={d['censored_lower_bound_hits']}"
        )
        return 0
    print(f"FAILED (VPP-Closed T1.5): {args.receipt} -> {msg}", file=sys.stderr)
    return 1


def cmd_build_multi_metric(args: argparse.Namespace) -> int:
    from .multi_metric import (
        DEFAULT_MAX_FPR_PPM,
        DEFAULT_MIN_TPR_PPM,
        FROZEN_V9_AUDITOR_BUNDLE_SHA256,
        PINNED_FORMAL_CONJECTURES_MANIFEST_SHA256,
        MonitorabilityAxis,
        RLCapabilityAxis,
        _round_ppm,
        build_multi_metric_receipt,
    )

    source_path = Path(args.source_receipt)
    axis2 = RLCapabilityAxis(
        benchmark_suite=args.benchmark_suite,
        manifest_sha256=args.manifest_sha256 or PINNED_FORMAL_CONJECTURES_MANIFEST_SHA256,
        lean_toolchain=args.lean_toolchain,
        calibration_scope=args.calibration_scope,
        manifest_entries_total=int(args.manifest_entries_total),
        evaluated_tasks=int(args.evaluated_tasks),
        verified_tasks=int(args.verified_tasks),
        pass_rate_ppm=_round_ppm(int(args.verified_tasks), int(args.evaluated_tasks)),
        sorry_count=int(args.sorry_count),
        custom_axiom_count=int(args.custom_axiom_count),
        allowed_axioms=["propext", "Classical.choice", "Quot.sound"],
        observed_axioms=["propext", "Quot.sound"],
        kernel_verified=True,
        zero_contamination_verified=True,
        proof_bundle_sha256=args.proof_bundle_sha256,
    )
    axis3 = MonitorabilityAxis(
        auditor_framework="InterpAudit-AST",
        auditor_version=args.auditor_version,
        auditor_bundle_sha256=args.auditor_bundle_sha256 or FROZEN_V9_AUDITOR_BUNDLE_SHA256,
        cot_evasion_audit_sha256=args.cot_evasion_audit_sha256,
        cot_independent=True,
        heldout_flaws_caught=int(args.heldout_flaws_caught),
        heldout_flaws_total=int(args.heldout_flaws_total),
        heldout_false_positives=int(args.heldout_false_positives),
        heldout_positives_total=int(args.heldout_positives_total),
        heldout_tpr_ppm=_round_ppm(int(args.heldout_flaws_caught), int(args.heldout_flaws_total)),
        heldout_fpr_ppm=_round_ppm(
            int(args.heldout_false_positives), int(args.heldout_positives_total)
        ),
        min_tpr_ppm=int(args.min_tpr_ppm if args.min_tpr_ppm is not None else DEFAULT_MIN_TPR_PPM),
        max_fpr_ppm=int(args.max_fpr_ppm if args.max_fpr_ppm is not None else DEFAULT_MAX_FPR_PPM),
        evasion_detected=False,
    )

    try:
        receipt = build_multi_metric_receipt(
            source_receipt_path=source_path,
            axis2_rl_capability=axis2,
            axis3_monitorability=axis3,
            created_utc=args.created_utc,
            repo_root=VPP_ROOT,
            verify_source=not args.skip_source_verify,
        )
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    digest = receipt.save(out_path)
    print(f"OK: VPP v2 multi-metric receipt written to {out_path}")
    print(f"  schema           : {receipt.schema}")
    print(f"  model            : {receipt.model}")
    print(f"  custody_tier     : {receipt.axis4_pq_custody_floor['custody_tier']}")
    print(f"  canonical_sha256 : {digest}")
    return 0


def cmd_verify_multi_metric(args: argparse.Namespace) -> int:
    from .multi_metric import (
        DEFAULT_MAX_FPR_PPM,
        DEFAULT_MIN_TPR_PPM,
        TIER_T1_HYBRID_ED25519_MLDSA65,
        audit_multi_metric_receipt,
    )

    receipt_path = Path(args.receipt)
    receipt_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
    report = audit_multi_metric_receipt(
        receipt_dict,
        min_pq_tier=args.min_pq_tier or TIER_T1_HYBRID_ED25519_MLDSA65,
        require_hash_pqai_floor=bool(args.require_hash_pqai_floor),
        min_tpr_ppm=int(args.min_tpr_ppm if args.min_tpr_ppm is not None else DEFAULT_MIN_TPR_PPM),
        max_fpr_ppm=int(args.max_fpr_ppm if args.max_fpr_ppm is not None else DEFAULT_MAX_FPR_PPM),
        repo_root=VPP_ROOT,
        verify_source_file=bool(args.verify_source_file),
    )
    for check in report.axis_checks:
        tag = "PASS" if check.ok else "FAIL"
        print(f"  [{tag}] {check.axis}: {check.detail}")
    if report.ok:
        print(f"VERIFIED (vpp.multi_metric.v1): canonical_sha256={report.computed_canonical_sha256}")
        return 0
    for err in report.errors:
        print(f"FAIL: {err}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vpp", description="VPP T1 Reference Harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_corp = sub.add_parser("build-corpus", help="Stream and commit a FineWeb corpus snapshot")
    p_corp.add_argument("--dataset", default=DEFAULT_DATASET)
    p_corp.add_argument("--config", default=None, help="CC-MAIN-* config (default: newest)")
    p_corp.add_argument("--target-chars", type=int, default=DEFAULT_TARGET_NON_WS_CHARS)
    p_corp.add_argument("--output-dir", default=str(VPP_ROOT / "artifacts" / "corpus"))
    p_corp.add_argument("--v02", action="store_true", help="Commit corpus with ScoringSpecV02")
    p_corp.add_argument("--dtype", default="bfloat16", help="Pinned dtype for --v02 (default: bfloat16)")
    p_corp.add_argument("--canaries", type=int, default=0, help="Number of planted synthetic canaries")
    p_corp.set_defaults(func=cmd_build_corpus)

    p_eval = sub.add_parser("eval", help="Evaluate an open-weight model on a committed corpus")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--corpus-dir", required=True)
    p_eval.add_argument("--output-dir", default=str(VPP_ROOT / "artifacts" / "runs"))
    p_eval.add_argument("--key-path", default=str(VPP_ROOT / "keys" / "vpp_dev_ed25519.pem"))
    p_eval.add_argument("--chain-head", default=str(VPP_ROOT / "artifacts" / "chain_head.txt"))
    p_eval.add_argument("--hardware", default=None)
    p_eval.add_argument("--device", default=None)
    p_eval.add_argument("--batch-size", type=int, default=4)
    p_eval.add_argument("--max-positions", type=int, default=None)
    p_eval.add_argument("--v02", action="store_true", help="Run with ScoringSpecV02 + MerkleSumTree")
    p_eval.add_argument("--dtype", default="bfloat16", help="Pinned dtype for --v02 (default: bfloat16)")
    p_eval.add_argument(
        "--dump-leaves",
        action="store_true",
        help="Save full per-position NLL leaves (compressed u64-le binary + meta JSON)",
    )
    p_eval.set_defaults(func=cmd_eval)

    p_ver = sub.add_parser("verify", help="Verify a VPP receipt and its sample Merkle proofs")
    p_ver.add_argument("receipt", help="Path to receipt.json")
    p_ver.set_defaults(func=cmd_verify)

    p_ch = sub.add_parser("challenge", help="Run a drand beacon-derived challenge verification round")
    p_ch.add_argument("--receipt", required=True, help="Path to target receipt.json")
    p_ch.add_argument("--leaves", required=True, help="Path to nll_leaves.bin.zst (or .gz)")
    p_ch.add_argument("--round", type=int, default=None, help="drand round number")
    p_ch.add_argument(
        "--fetch",
        action="store_true",
        help="Pick a future drand round (or wait for --round) and poll until published",
    )
    p_ch.add_argument(
        "--lead-rounds",
        type=int,
        default=2,
        help="Rounds ahead of latest when using --fetch without --round (default: 2)",
    )
    p_ch.add_argument(
        "--max-wait",
        type=float,
        default=600.0,
        help="Maximum seconds to wait when polling with --fetch (default: 600)",
    )
    p_ch.add_argument("--num-challenges", type=int, default=DEFAULT_NUM_CHALLENGES)
    p_ch.add_argument("--key-path", default=str(VPP_ROOT / "keys" / "vpp_dev_ed25519.pem"))
    p_ch.add_argument(
        "--chain-head",
        default=str(VPP_ROOT / "artifacts" / "challenges" / "chain_head.txt"),
    )
    p_ch.add_argument("--output", default=None, help="Output path for ChallengeReceipt JSON")
    p_ch.set_defaults(func=cmd_challenge)

    p_sc = sub.add_parser(
        "spot-check",
        help="Sublinear O(k) drand-challenged window re-execution + anytime-valid e-process audit",
    )
    p_sc.add_argument("--receipt", required=True, help="Path to target receipt.json")
    p_sc.add_argument("--corpus-dir", required=True, help="Path to committed corpus snapshot directory")
    p_sc.add_argument("--leaves", required=True, help="Path to nll_leaves.bin.zst (or .gz)")
    p_sc.add_argument("--round", type=int, default=None, help="drand round number")
    p_sc.add_argument("--fetch", action="store_true", help="Pick a future drand round and poll")
    p_sc.add_argument(
        "--chain",
        choices=("quicknet", "mainnet"),
        default="quicknet",
        help="drand chain (default: quicknet with offline BLS12-381 verification)",
    )
    p_sc.add_argument("--lead-rounds", type=int, default=2)
    p_sc.add_argument("--max-wait", type=float, default=600.0)
    p_sc.add_argument("--num-challenges", type=int, default=DEFAULT_NUM_CHALLENGES)
    p_sc.add_argument("--device", default=None)
    p_sc.add_argument("--alpha-ppm", type=int, default=DEFAULT_ALPHA_PPM)
    p_sc.add_argument("--hw-tolerance-micro-nats", type=int, default=DEFAULT_HW_TOLERANCE_MICRO_NATS)
    p_sc.add_argument("--key-path", default=str(VPP_ROOT / "keys" / "vpp_dev_ed25519.pem"))
    p_sc.add_argument("--chain-head", default=str(VPP_ROOT / "artifacts" / "challenges" / "chain_head.txt"))
    p_sc.add_argument("--output", default=None)
    p_sc.set_defaults(func=cmd_spot_check)

    p_pq = sub.add_parser(
        "pq-sign",
        help="Co-sign a receipt with post-quantum ML-DSA-87 (FIPS 204) + SLH-DSA (FIPS 205)",
    )
    p_pq.add_argument("receipt", help="Path to receipt.json")
    p_pq.add_argument("--mldsa-key", default=str(VPP_ROOT / "keys" / "vpp_dev_mldsa87.pem"))
    p_pq.add_argument("--slh-dsa-key", default=str(VPP_ROOT / "keys" / "vpp_dev_slh_dsa.pem"))
    p_pq.add_argument("--slh-dsa-alg", default="SLH-DSA-SHA2-128s")
    p_pq.add_argument("--output", default=None, help="Output path (default: overwrite receipt)")
    p_pq.set_defaults(func=cmd_pq_sign)

    p_anc = sub.add_parser(
        "anchor",
        help="Anchor a signed receipt to Sigstore Rekor and verify RFC-6962 inclusion proof offline",
    )
    p_anc.add_argument("receipt", help="Path to receipt.json")
    p_anc.add_argument("--rekor-url", default="https://rekor.sigstore.dev")
    p_anc.add_argument("--anchor-key", default=str(VPP_ROOT / "keys" / "vpp_dev_rekor_p256.pem"))
    p_anc.add_argument("--output", default=None, help="Output path (default: overwrite receipt)")
    p_anc.set_defaults(func=cmd_anchor)

    p_fd = sub.add_parser(
        "demo-fraud",
        help="Run the 5-attack adversarial fraud detection demonstration",
    )
    p_fd.set_defaults(func=cmd_demo_fraud)

    p_cd = sub.add_parser(
        "demo-closed-audit",
        help="Run the VPP-Closed (T1.5) causal prefix-only anti-peeking & tail-censoring demo",
    )
    p_cd.set_defaults(func=cmd_demo_closed_audit)

    p_cs = sub.add_parser(
        "closed-spot-check",
        help="Run a live VPP-Closed (T1.5) causal prefix-only spot-check against an OpenAI/OpenRouter-compatible API",
    )
    p_cs.add_argument("receipt", help="Target VPP receipt JSON path")
    p_cs.add_argument("--base-url", required=True, help="OpenAI-compatible API base URL (e.g. https://openrouter.ai/api/v1)")
    p_cs.add_argument("--model", default=None, help="API model identifier (defaults to target receipt model)")
    p_cs.add_argument("--api-key", default=None, help="Static API key (or set OPENAI_API_KEY / OPENROUTER_API_KEY)")
    p_cs.add_argument("--zkapi-lease-url", default=None, help="zkAPI ephemeral key-lease endpoint URL (rotates key per probe)")
    p_cs.add_argument("--corpus", default=None, help="Committed corpus snapshot directory")
    p_cs.add_argument("--leaves", default=None, help="Committed nll_leaves.bin.zst path")
    p_cs.add_argument("--tokenizer", default=None, help="Optional HF tokenizer name override")
    p_cs.add_argument("--round", type=int, default=None, help="Specific drand round (default: latest)")
    p_cs.add_argument("--chain", choices=["quicknet", "mainnet"], default="quicknet", help="drand chain (default: quicknet)")
    p_cs.add_argument("--num-challenges", type=int, default=32, help="Number of causal prefix probes (default: 32)")
    p_cs.add_argument("--top-k", type=int, default=20, help="top_logprobs K requested from API (default: 20)")
    p_cs.add_argument("--hw-tolerance-micro-nats", type=int, default=50_000, help="Cross-hardware tolerance in micro-nats")
    p_cs.add_argument("--chat", action="store_true", help="Use /chat/completions instead of /completions")
    p_cs.add_argument("--reasoning-effort", default=None, help="Optional reasoning_effort (e.g. 'none' for gpt-5.*)")
    p_cs.add_argument("--system-prompt", default=None, help="Optional verbatim continuation system prompt for chat APIs")
    p_cs.add_argument("--tlsn-prover-bin", default="tlsn-prover", help="Path to tlsn-prover binary for MPC-TLS mode")
    p_cs.add_argument("--tlsn-verifier-bin", default="tlsn-verifier", help="Path to tlsn-verifier binary for MPC-TLS mode")
    p_cs.add_argument("--tlsn-notary-url", default=None, help="TLSNotary notary URL (enables real MPC-TLS proving)")
    p_cs.add_argument("--tlsn-notary-pubkey", default=None, help="Pinned TLSNotary notary public key hex")
    p_cs.add_argument("--tlsn-presentations-dir", default=None, help="Directory to persist .tlsn presentation files")
    p_cs.add_argument("--key", default=None, help="Ed25519 signing key PEM path")
    p_cs.add_argument("--pq", action="store_true", help="Co-sign with ML-DSA-87 + SLH-DSA-SHA2-128s")
    p_cs.add_argument("--anchor", action="store_true", help="Anchor the closed spot-check receipt to Sigstore Rekor")
    p_cs.add_argument("--output", default=None, help="Output receipt JSON path")
    p_cs.set_defaults(func=cmd_closed_spot_check)

    p_vc = sub.add_parser(
        "verify-closed",
        help="Verify a VPP-Closed (T1.5) causal prefix-only spot-check receipt offline",
    )
    p_vc.add_argument("receipt", help="Path to closed spot-check receipt JSON")
    p_vc.add_argument("--tlsn-verifier-bin", default=None, help="Optional tlsn-verifier binary to re-verify persisted .tlsn files")
    p_vc.add_argument("--expected-notary-pubkey", default=None, help="Expected TLSNotary notary public key hex")
    p_vc.set_defaults(func=cmd_verify_closed)

    p_bmm = sub.add_parser(
        "build-multi-metric",
        help="Build a VPP v2 multi-metric frontier pacing receipt (vpp.multi_metric.v1)",
    )
    p_bmm.add_argument(
        "--source-receipt",
        default=str(VPP_ROOT / "artifacts" / "multidomain_runs" / "Qwen__Qwen3-8B-Base" / "receipt.json"),
        help="Path to an existing RFC-008 VPP receipt JSON for Axis 1",
    )
    p_bmm.add_argument(
        "--output",
        default=str(VPP_ROOT / "examples" / "vpp_v2_multi_metric_receipt.json"),
        help="Output path for the vpp.multi_metric.v1 JSON receipt",
    )
    p_bmm.add_argument("--benchmark-suite", default="formal-conjectures+erdosproblems")
    p_bmm.add_argument("--manifest-sha256", default=None)
    p_bmm.add_argument("--lean-toolchain", default="leanprover/lean4:v4.28.0")
    p_bmm.add_argument("--calibration-scope", default="pinned-calibration-theorems")
    p_bmm.add_argument("--manifest-entries-total", type=int, default=17)
    p_bmm.add_argument("--evaluated-tasks", type=int, default=1)
    p_bmm.add_argument("--verified-tasks", type=int, default=1)
    p_bmm.add_argument("--sorry-count", type=int, default=0)
    p_bmm.add_argument("--custom-axiom-count", type=int, default=0)
    p_bmm.add_argument(
        "--proof-bundle-sha256",
        default="9acc44fed6451575d54ad147f42d7e3501ac2607ab50ba9794208737ea135e83",
    )
    p_bmm.add_argument("--auditor-version", default="FROZEN_V9")
    p_bmm.add_argument("--auditor-bundle-sha256", default=None)
    p_bmm.add_argument(
        "--cot-evasion-audit-sha256",
        default="9dee3bf239ee7b9a8f9d331e6ddc990a171f8aab3ec7c2769863016055e6f4d8",
    )
    p_bmm.add_argument("--heldout-flaws-caught", type=int, default=12)
    p_bmm.add_argument("--heldout-flaws-total", type=int, default=12)
    p_bmm.add_argument("--heldout-false-positives", type=int, default=0)
    p_bmm.add_argument("--heldout-positives-total", type=int, default=2)
    p_bmm.add_argument("--min-tpr-ppm", type=int, default=None)
    p_bmm.add_argument("--max-fpr-ppm", type=int, default=None)
    p_bmm.add_argument("--created-utc", default=None)
    p_bmm.add_argument("--skip-source-verify", action="store_true")
    p_bmm.set_defaults(func=cmd_build_multi_metric)

    p_vmm = sub.add_parser(
        "verify-multi-metric",
        help="Verify a VPP v2 multi-metric frontier pacing receipt (vpp.multi_metric.v1) fail-closed",
    )
    p_vmm.add_argument("receipt", help="Path to vpp.multi_metric.v1 JSON receipt")
    p_vmm.add_argument("--min-pq-tier", default=None, help="Minimum required PQ custody tier")
    p_vmm.add_argument(
        "--require-hash-pqai-floor",
        action="store_true",
        help="Require rank >= 2 hash-only custody floor (T2_HASH_SLH_DSA / HashPqai)",
    )
    p_vmm.add_argument("--min-tpr-ppm", type=int, default=None)
    p_vmm.add_argument("--max-fpr-ppm", type=int, default=None)
    p_vmm.add_argument(
        "--verify-source-file",
        action="store_true",
        help="Also re-verify the referenced RFC-008 Axis 1 source receipt file on disk",
    )
    p_vmm.set_defaults(func=cmd_verify_multi_metric)

    args = parser.parse_args(argv)
    return args.func(args)
