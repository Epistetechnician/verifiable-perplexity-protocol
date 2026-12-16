"""Tests for VPP-Closed (T1.5): Causal Prefix-Only Verifiable Perplexity for Closed APIs."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from vpp.canon import canonical_digest
from vpp.challenge import DRAND_QUICKNET_CHAIN_HASH, DrandBeacon
from vpp.leaves import save_nll_leaves
from vpp.closed_api import (
    CLAIM_CEILING_CLOSED,
    CLOSED_SPOTCHECK_FORMAT,
    MICRO_SCALE,
    OpenAICompatibleCausalBackend,
    censored_nll_lower_bound_micro_nats,
    execute_closed_spot_check,
    run_closed_api_peeking_demo,
    verify_closed_spot_check_receipt,
)
from vpp.merkle import MerkleSumTree, MerkleTree, encode_u64_le
from vpp.pq import MLDSA87Keypair, SLHDSAKeypair
from vpp.receipts import load_or_create_keypair, sign_receipt
from vpp.scoring import aggregate_metrics

# Real immutable drand quicknet round 1 vector (verified offline via BLS12-381)
QUICKNET_R1_SIG = (
    "b55e7cb2d5c613ee0b2e28d6750aabbb78c39dcc96bd9d38c2c2e12198df9557"
    "1de8e8e402a0cc48871c7089a2b3af4b"
)
QUICKNET_R1_RAND = "1466a6cd24e327188770752f6134001c64d6efcc590ccc26b721611ad96f165a"
QUICKNET_R1_TIME_UNIX = 1692803367
QUICKNET_R1_TIME_ISO = "2023-08-23T15:09:27Z"


def _make_receipt_and_leaves(tmp_path: Path, leaves: list[int]) -> tuple[Path, Path]:
    mt = MerkleTree([encode_u64_le(v) for v in leaves])
    mst = MerkleSumTree(leaves)
    metrics = aggregate_metrics(sum(leaves), len(leaves), len(leaves) * 4)
    spec = {"version": "0.2"}
    unsigned = {
        "receipt_format": "vpp-receipt-0.2",
        "model": "closed-lab/frontier-sim",
        "model_revision": "api-2026-12",
        "claim_ceiling": CLAIM_CEILING_CLOSED,
        "corpus_merkle_root": "a" * 64,
        "corpus_commitment": {"merkle_root": "a" * 64},
        "scoring_spec_hash": canonical_digest(spec),
        "scoring_spec": spec,
        "model_weights_sha256": "closed-api-unknown",
        "tokenizer_hash": "c" * 64,
        "harness_version": "0.4.0",
        "wall_clock_seconds": 1,
        "hardware": {"provider": "closed-api"},
        "env_versions": {"python": "3.14", "torch": "api", "transformers": "api"},
        "prev_receipt_digest": None,
        "nll_merkle_root": mt.root_hex,
        "nll_sum_merkle_root": mst.root_hex,
        "total_nll_micro_nats": metrics.total_nll_micro_nats,
        "total_positions": metrics.total_positions,
        "total_utf8_bytes": metrics.total_utf8_bytes,
        "mean_nll_per_token_micro_nats": metrics.mean_nll_per_token_micro_nats,
        "bits_per_byte_micro": metrics.bits_per_byte_micro,
        "timestamp": "2023-08-23T15:00:00Z",  # strictly predates quicknet round 1
        "caveats": [],
    }
    priv, pub_hex = load_or_create_keypair(tmp_path / "ed25519.pem")
    receipt = sign_receipt(unsigned, priv, pub_hex)
    r_path = tmp_path / "receipt.json"
    r_path.write_text(json.dumps(receipt.to_dict(), indent=2), encoding="utf-8")
    l_path, _ = save_nll_leaves(leaves, tmp_path)
    return r_path, l_path


def test_censored_nll_lower_bound_theorem():
    # Top-2 probabilities: 0.6 and 0.35 => residual mass = 0.05 < q_(2)=0.35
    # So any unseen token outside top-2 MUST have p <= 0.05 => NLL >= -ln(0.05) = 2.99573 nats
    top = {"a": math.log(0.6), "b": math.log(0.35)}
    exact_a, in_a, res_a = censored_nll_lower_bound_micro_nats(top, "a")
    assert in_a is True
    assert abs(exact_a - round(-math.log(0.6) * MICRO_SCALE)) <= 1
    assert abs(res_a - 50_000) <= 1

    lb_c, in_c, _ = censored_nll_lower_bound_micro_nats(top, "unseen_tail")
    assert in_c is False
    assert abs(lb_c - round(-math.log(0.05) * MICRO_SCALE)) <= 2

    # When q_(K) < residual (e.g. 0.02 vs 0.80), bound uses q_(K)=0.02 => NLL >= -ln(0.02)
    top2 = {"x": math.log(0.18), "y": math.log(0.02)}
    lb_z, in_z, _ = censored_nll_lower_bound_micro_nats(top2, "other")
    assert in_z is False
    assert abs(lb_z - round(-math.log(0.02) * MICRO_SCALE)) <= 2


def test_closed_api_peeking_demo_all_three_scenarios():
    results = run_closed_api_peeking_demo()
    assert len(results) == 3
    for r in results:
        assert r["passed_expectation"] is True, f"Failed scenario: {r}"
    assert results[0]["verdict"] == "CONSISTENT"
    assert results[1]["verdict"] == "FRAUD_DETECTED"
    assert results[2]["verdict"] == "FRAUD_DETECTED"


def test_closed_spot_check_end_to_end_http_privacy_pq_and_bls(tmp_path: Path):
    """Full end-to-end test over real localhost HTTP OpenAI-compatible server:
    - Verifies causal prefix-only queries (never sends target token)
    - Verifies zkAPI ephemeral key rotation via key_provider
    - Verifies ZERO private corpus text leaks into ClosedSpotCheckReceipt
    - Verifies offline drand quicknet BLS12-381 + triple-hybrid Ed25519+ML-DSA-87+SLH-DSA
    """
    n_pos = 128
    secret_sentinel = "TOP_SECRET_PRIVATE_CORPUS_SENTINEL_99481"
    top_map = {f"tok_{j}": math.log(0.8 / 10.0) for j in range(10)}
    # True NLLs: exact for even positions, censored tail (5.5 nats) for odd positions
    leaves = [
        int(round(-top_map[f"tok_{i % 10}"] * MICRO_SCALE)) if i % 2 == 0 else 5_500_000
        for i in range(n_pos)
    ]
    r_path, l_path = _make_receipt_and_leaves(tmp_path, leaves)

    seen_auth_headers: list[str] = []
    seen_prompts: list[str] = []

    class MockOpenAIHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_auth_headers.append(self.headers.get("Authorization", ""))
            seen_prompts.append(body["prompt"])
            resp = {
                "id": "cmpl-test",
                "choices": [{"text": "tok_0", "logprobs": {"top_logprobs": [top_map]}}],
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        lease_counter = {"n": 0}

        def zkapi_ephemeral_key_provider() -> tuple[str, str]:
            lease_counter["n"] += 1
            return f"sk-zkapi-ephemeral-{lease_counter['n']}", f"zkapi-lease-{lease_counter['n']}"

        backend = OpenAICompatibleCausalBackend(
            base_url=f"http://127.0.0.1:{port}",
            model="closed-lab/frontier-sim",
            key_provider=zkapi_ephemeral_key_provider,
            use_completions_endpoint=True,
        )

        def resolver(pos: int) -> tuple[str, str]:
            prefix = f"{secret_sentinel} prefix_for_pos_{pos}"
            target = f"tok_{pos % 10}" if pos % 2 == 0 else f"tail_target_{pos}"
            return prefix, target

        beacon = DrandBeacon(
            round=1,
            randomness=QUICKNET_R1_RAND,
            signature=QUICKNET_R1_SIG,
            timestamp_unix=QUICKNET_R1_TIME_UNIX,
            endpoint="https://api.drand.sh",
            chain_hash=DRAND_QUICKNET_CHAIN_HASH,
        )

        out_path = tmp_path / "closed_spotcheck.json"
        sc, _ = execute_closed_spot_check(
            r_path,
            l_path,
            resolver,
            backend,
            beacon,
            key_path=tmp_path / "auditor_ed25519.pem",
            output_path=out_path,
            num_challenges=24,
            top_k=10,
            key_lease_mode="zkapi-ephemeral",
            tlsn_attestation={
                "protocol": "vpp-redacted-transcript-commitment",
                "mode": "redacted-digest-commitment",
                "server_name": "127.0.0.1",
                "transcript_merkle_digest": "ab" * 32,
                "redacted": True,
            },
            mldsa_keypair=MLDSA87Keypair.generate(),
            slh_dsa_keypair=SLHDSAKeypair.generate(),
        )

        assert sc.receipt_format == CLOSED_SPOTCHECK_FORMAT
        assert sc.overall_pass is True
        assert sc.exact_hits > 0 and sc.censored_lower_bound_hits > 0
        assert len(set(seen_auth_headers)) == 24  # every query got a fresh unlinkable zkAPI key!

        # Strict privacy guarantee: ZERO raw corpus text leaked into saved receipt!
        saved_text = out_path.read_text(encoding="utf-8")
        assert secret_sentinel not in saved_text
        assert "prefix_for_pos_" not in saved_text
        assert "tail_target_" not in saved_text

        # Strict causal guarantee: target token was NEVER sent inside the prompt!
        for prompt in seen_prompts:
            assert "tail_target_" not in prompt

        # Full offline verification (Ed25519 + ML-DSA-87 + SLH-DSA + quicknet BLS12-381 + ordering)
        ok, msg = verify_closed_spot_check_receipt(sc, require_pass=True, require_bls=True)
        assert ok, msg

        # Tamper test: flipping overall_pass fails signature
        tampered = sc.to_dict()
        tampered["overall_pass"] = False
        ok_t, _ = verify_closed_spot_check_receipt(tampered)
        assert not ok_t
    finally:
        server.shutdown()


def test_zkapi_lease_provider_and_tlsn_attestor_and_live_receipt() -> None:
    from vpp.closed_api import TLSNotaryAttestor, ZkApiKeyLeaseProvider

    counter = 0

    class LeaseHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            pass

        def do_POST(self) -> None:
            nonlocal counter
            counter += 1
            raw = json.dumps({"api_key": f"sk-zk-{counter}", "lease_id": f"lease-{counter}"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), LeaseHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        provider = ZkApiKeyLeaseProvider(f"http://127.0.0.1:{port}/zkapi/lease")
        k1, l1 = provider()
        k2, l2 = provider()
        assert (k1, l1) == ("sk-zk-1", "lease-1")
        assert (k2, l2) == ("sk-zk-2", "lease-2")
    finally:
        srv.shutdown()
        srv.server_close()

    att = TLSNotaryAttestor("api.example.com")
    att.record_response_digest("aa" * 32)
    att.record_response_digest("bb" * 32)
    att_dict = att.build_attestation()
    assert att_dict["server_host"] == "api.example.com"
    assert att_dict["num_responses_committed"] == 2
    assert "Authorization" in att_dict["redacted_fields"]

    live_receipt = Path(__file__).resolve().parent.parent / (
        "artifacts/challenges/HuggingFaceTB__SmolLM2-135M_closed_spotcheck_live.json"
    )
    if live_receipt.exists():
        d = json.loads(live_receipt.read_text(encoding="utf-8"))
        ok, msg = verify_closed_spot_check_receipt(d)
        assert ok, f"Live VPP-Closed receipt failed offline verification: {msg}"
        assert d["eprocess_transcript"]["verdict"] == "CONSISTENT"
        assert "rekor_anchor" in d
        assert "pq_signatures" in d


def test_committed_live_openai_luna_receipt_verifies_offline() -> None:
    p = (
        Path(__file__).resolve().parent.parent
        / "artifacts/challenges/openai__gpt-5.6-luna_closed_spotcheck_live.json"
    )
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    ok, msg = verify_closed_spot_check_receipt(d)
    assert ok, msg
    assert d["target_model"] == "gpt-5.6-luna"
    assert d["eprocess_transcript"]["verdict"] == "CONSISTENT"
    assert d["exact_hits"] == 4
    assert d["censored_lower_bound_hits"] == 16
    assert "rekor_anchor" in d
    assert "pq_signatures" in d


def test_tlsn_mpc_tls_prover_verifier_adapter_end_to_end(tmp_path: Path) -> None:
    """Exercise TLSNotaryProverClient + verify_tlsn_attestation end-to-end with
    executable prover/verifier CLIs, env-based secret passing, and tamper rejection.
    """
    import stat
    import sys

    from vpp.tlsn import TLSNotaryProverClient, verify_tlsn_attestation

    prover_script = tmp_path / "mock-tlsn-prover"
    verifier_script = tmp_path / "mock-tlsn-verifier"

    prover_script.write_text(
        f"""#!{sys.executable}
import argparse, hashlib, json, os, sys
p = argparse.ArgumentParser()
p.add_argument("--url", required=True)
p.add_argument("--server-name", required=True)
p.add_argument("--notary-url", required=True)
p.add_argument("--redact-header", action="append", default=[])
p.add_argument("--redact-json-key", action="append", default=[])
p.add_argument("--request-file", required=True)
p.add_argument("--output-presentation", required=True)
p.add_argument("--output-response", required=True)
args = p.parse_args()
# Secret must arrive via env var, never CLI argv
assert "sk-ephemeral-secret" not in " ".join(sys.argv)
assert os.environ.get("VPP_TLSN_API_KEY") == "sk-ephemeral-secret"
assert "Authorization" in args.redact_header
assert "prompt" in args.redact_json_key
resp = {{
    "choices": [{{
        "logprobs": {{
            "top_logprobs": [{{" world": -0.2, " there": -1.8}}]
        }}
    }}]
}}
raw_resp = json.dumps(resp).encode("utf-8")
open(args.output_response, "wb").write(raw_resp)
pres = {{
    "server_name": args.server_name,
    "notary_url": args.notary_url,
    "resp_sha256": hashlib.sha256(raw_resp).hexdigest(),
    "redacted": args.redact_header + args.redact_json_key,
}}
open(args.output_presentation, "w", encoding="utf-8").write(json.dumps(pres))
""",
        encoding="utf-8",
    )
    verifier_script.write_text(
        f"""#!{sys.executable}
import argparse, json, sys
p = argparse.ArgumentParser()
p.add_argument("--presentation", required=True)
p.add_argument("--expected-server", required=True)
p.add_argument("--notary-pubkey", required=True)
args = p.parse_args()
data = json.load(open(args.presentation, encoding="utf-8"))
if data.get("server_name") != args.expected_server:
    sys.exit(2)
if args.notary_pubkey != "ab" * 32:
    sys.exit(3)
sys.exit(0)
""",
        encoding="utf-8",
    )
    prover_script.chmod(prover_script.stat().st_mode | stat.S_IEXEC)
    verifier_script.chmod(verifier_script.stat().st_mode | stat.S_IEXEC)

    pres_dir = tmp_path / "presentations"
    client = TLSNotaryProverClient(
        server_name="api.openai.com",
        notary_url="https://notary.pse.dev",
        notary_pubkey_hex="ab" * 32,
        prover_bin=str(prover_script),
        verifier_bin=str(verifier_script),
        presentations_dir=pres_dir,
    )
    backend = OpenAICompatibleCausalBackend(
        base_url="https://api.openai.com/v1",
        model="gpt-5.6-luna",
        api_key="sk-ephemeral-secret",
        use_completions_endpoint=True,
        tlsn_prover=client,
    )
    top_map, meta = backend.query_next_token_top_logprobs("hello", top_k=2)
    assert top_map[" world"] == -0.2
    assert meta["tlsn_transcript_sha256"] == client.presentations[0].presentation_sha256

    att = client.build_attestation()
    assert att["mode"] == "mpc-tls-verified"
    assert att["probe_count"] == 1

    ok, msg = verify_tlsn_attestation(
        att,
        verifier_bin=str(verifier_script),
        expected_notary_pubkey_hex="ab" * 32,
    )
    assert ok, msg

    # Wrong notary pubkey must fail
    ok_bad_pk, _ = verify_tlsn_attestation(
        att,
        verifier_bin=str(verifier_script),
        expected_notary_pubkey_hex="cd" * 32,
    )
    assert not ok_bad_pk

    # Tampered presentation file on disk must fail SHA-256 binding
    pres_file = Path(att["presentations"][0]["presentation_path"])
    pres_file.write_text('{"server_name": "evil.example"}', encoding="utf-8")
    ok_tampered, msg_tampered = verify_tlsn_attestation(
        att,
        verifier_bin=str(verifier_script),
    )
    assert not ok_tampered
    assert "sha256 mismatch" in msg_tampered


def test_committed_live_mpc_tls_verified_receipt_verifies_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the real Rust tlsn v0.1.0-beta.1 mpc-tls-verified receipt offline."""
    root = Path(__file__).resolve().parents[1]
    receipt_path = root / "artifacts" / "challenges" / "HuggingFaceTB__SmolLM2-135M_mpc_tls_live.json"
    assert receipt_path.exists()
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    att = data["tlsn_attestation"]
    assert att["mode"] == "mpc-tls-verified"
    assert att["probe_count"] == 16
    assert len(att["presentations"]) == 16

    ca_der = root / "artifacts" / "challenges" / "tlsn_smollm2_mpc" / "local_test_ca.der"
    monkeypatch.setenv("VPP_TLSN_CA_CERT_DER", str(ca_der))

    verifier_bin = root / "tools" / "vpp-tlsn" / "target" / "release" / "vpp-tlsn-verifier"
    ok, msg = verify_closed_spot_check_receipt(
        data,
        tlsn_verifier_bin=str(verifier_bin) if verifier_bin.exists() else None,
        expected_notary_pubkey_hex=att["notary_pubkey_hex"],
    )
    assert ok, msg

    # Ensure zero leaked ephemeral zkAPI keys in any persisted .tlsn presentation
    for entry in att["presentations"]:
        raw = (root / entry["presentation_path"]).read_bytes()
        assert b"zkapi-ephemeral-" not in raw




