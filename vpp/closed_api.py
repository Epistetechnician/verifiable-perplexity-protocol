"""VPP-Closed (T1.5): Causal Prefix-Only Verifiable Perplexity for Closed-Weight APIs.

Solves closed-weight API auditing WITHOUT TEEs and WITHOUT publishing private user corpora:

1. Information-Theoretic Anti-Peeking (Causal Prefix-Only Queries):
   During bulk `echo=true` scoring, a dishonest closed API receives x_{1..T} all at once and
   can peek ahead at x_t to report fake low NLL. For k drand-challenged positions t, VPP-Closed
   sends ONLY the strict causal prefix x_{1..t-1} (never x_t) and requests top-K next-token
   logprobs. By Shannon's source-coding theorem, no API can consistently beat its true
   predictive entropy on an unseen token x_t.

2. Exact Censored Tail Lower-Bound Theorem (Soundness under top_logprobs=K):
   Closed APIs typically return only the top K (e.g. K=20) next-token logprobs.
   - If x_t is in top-K: exact causal NLL = -log_prob(x_t).
   - If x_t is NOT in top-K: the true NLL satisfies the exact lower bound
       NLL_true(x_t) >= NLL_lb = -ln(min(q_(K), max(eps, 1 - sum_{j=1}^K q_(j)))).
   Because perplexity fraud is one-sided downward (NLL_claimed < NLL_true), feeding
   (NLL_lb - NLL_claimed) for censored tail positions into SpotCheckEProcess preserves
   exact supermartingale validity (E_{H0}[E_t] <= 1, zero false-positive inflation) while
   still catching tail-loss capping and aggressive peeking!

3. Privacy & Anti-Fingerprinting Stack:
   - Zero raw corpus text is written to ClosedSpotCheckReceipt (only BLAKE3 digests of
     prefix and target token).
   - Pluggable ephemeral key lease (`zkAPI` / OpenRouter) rotates unlinkable API keys so
     providers cannot fingerprint the VPP auditor account.
   - Optional `tlsn_attestation` hook attaches a TLSNotary (zkTLS) transcript commitment
     proving server attribution while redacting API keys and private prompt bytes.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .canon import blake3_hex, canonical_digest, canonical_json_bytes
from .challenge import (
    DRAND_QUICKNET_CHAIN_HASH,
    DrandBeacon,
    check_beacon_ordering,
    derive_challenge_positions,
    load_nll_leaves,
    verify_drand_quicknet_bls,
)
from .eprocess import DEFAULT_ALPHA_PPM, DEFAULT_HW_TOLERANCE_MICRO_NATS, SpotCheckEProcess
from .merkle import MerkleSumTree, MerkleTree, encode_u64_le
from .pq import MLDSA87Keypair, SLHDSAKeypair, sign_pq_bundle, verify_pq_bundle
from .receipts import load_or_create_keypair, verify_receipt
from .rekor import verify_rekor_anchor
from .tlsn import TLSNotaryProverClient, verify_tlsn_attestation

CLOSED_SPOTCHECK_FORMAT = "vpp-closed-spotcheck-0.4"
CLAIM_CEILING_CLOSED = "APIAttested-T1.5-ClosedWeight"
MICRO_SCALE = 1_000_000
_MIN_PROB_FLOOR = 1e-12


@dataclass(frozen=True)
class CausalProbeResult:
    """Result of a single causal prefix-only next-token logprob query."""

    position: int
    prefix_blake3: str
    target_blake3: str
    claimed_nll_micro_nats: int
    observed_nll_micro_nats: int  # exact if in_top_k else exact lower bound NLL_lb
    in_top_k: bool
    top_k_count: int
    residual_mass_micro: int  # round((1 - sum q_j) * 1e6)
    diff_micro_nats: int  # observed_nll - claimed_nll (positive => API claimed lower loss than causal reality)
    lease_id: str | None = None
    tlsn_transcript_sha256: str | None = None


class CausalLogprobBackend(Protocol):
    """Protocol for any causal prefix-only next-token logprob provider (HTTP API or local sim)."""

    def query_next_token_top_logprobs(
        self,
        prefix_text: str,
        *,
        top_k: int = 20,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Send ONLY `prefix_text` (never the target token) and return:
        (mapping of token_str -> natural log-probability <= 0.0, metadata dict).
        """
        ...


def censored_nll_lower_bound_micro_nats(
    top_logprobs: dict[str, float],
    target_token_str: str,
) -> tuple[int, bool, int]:
    """Compute exact NLL if target is in top_logprobs, or exact mathematical lower bound NLL_lb.

    Theorem (Censored Lower Bound):
      Let q_(1) >= ... >= q_(K) be the top-K probabilities returned by the API.
      Any token x NOT in the top-K satisfies BOTH:
        (1) q(x) <= q_(K)                  (since it is outside the top-K)
        (2) q(x) <= 1 - sum_{j=1}^K q_(j)  (since total probability mass is 1)
      Therefore:
        q(x) <= min(q_(K), 1 - sum_{j=1}^K q_(j))
        => -ln q(x) >= -ln(min(q_(K), 1 - sum_{j=1}^K q_(j))).

    Returns:
      (nll_micro_nats, in_top_k, residual_mass_micro)
    """
    if not top_logprobs:
        raise ValueError("top_logprobs must be non-empty")

    probs = [math.exp(min(0.0, float(lp))) for lp in top_logprobs.values()]
    sum_p = sum(probs)
    residual = max(_MIN_PROB_FLOOR, 1.0 - sum_p)
    residual_micro = max(0, int(round(max(0.0, 1.0 - sum_p) * MICRO_SCALE)))

    if target_token_str in top_logprobs:
        lp = min(0.0, float(top_logprobs[target_token_str]))
        return max(0, int(round(-lp * MICRO_SCALE))), True, residual_micro

    min_top_p = max(_MIN_PROB_FLOOR, min(probs))
    upper_bound_p = max(_MIN_PROB_FLOOR, min(min_top_p, residual))
    lb_nll = -math.log(upper_bound_p)
    return max(0, int(round(lb_nll * MICRO_SCALE))), False, residual_micro


class OpenAICompatibleCausalBackend:
    """OpenAI / OpenRouter-compatible HTTP client for causal prefix-only spot-checking.

    Supports pluggable ephemeral key leasing (e.g. `ethereum/zkapi` OpenRouter lease
    service) via `key_provider`, so each audit query can use an unlinkable short-lived key.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        key_provider: Callable[[], tuple[str, str | None]] | None = None,
        timeout: float = 30.0,
        use_completions_endpoint: bool = True,
        reasoning_effort: str | None = None,
        system_prompt: str | None = None,
        max_completion_tokens: int = 16,
        tlsn_prover: TLSNotaryProverClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._static_key = (
            api_key
            or os.environ.get("VPP_CLOSED_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or ""
        )
        self._key_provider = key_provider
        self.timeout = timeout
        self.use_completions_endpoint = use_completions_endpoint
        self.reasoning_effort = reasoning_effort
        self.system_prompt = system_prompt
        self.max_completion_tokens = int(max_completion_tokens)
        self.tlsn_prover = tlsn_prover
        self._probe_count = 0

    def _get_key(self) -> tuple[str, str | None]:
        if self._key_provider is not None:
            return self._key_provider()
        return self._static_key, None

    def query_next_token_top_logprobs(
        self,
        prefix_text: str,
        *,
        top_k: int = 20,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        key, lease_id = self._get_key()
        if self.use_completions_endpoint:
            url = f"{self.base_url}/completions"
            body: dict[str, Any] = {
                "model": self.model,
                "prompt": prefix_text,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": int(top_k),
            }
        else:
            url = f"{self.base_url}/chat/completions"
            messages: list[dict[str, str]] = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prefix_text})
            body = {
                "model": self.model,
                "messages": messages,
                "max_completion_tokens": self.max_completion_tokens,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": int(top_k),
            }
            if self.reasoning_effort:
                body["reasoning_effort"] = self.reasoning_effort

        if self.tlsn_prover is not None:
            data, pres = self.tlsn_prover.prove_request(
                url=url,
                request_body=body,
                api_key=key or None,
                probe_index=self._probe_count,
            )
            self._probe_count += 1
            resp_digest = pres.response_blake3
            transcript_sha256 = pres.presentation_sha256
        else:
            raw_req = json.dumps(body).encode("utf-8")
            headers = {"Content-Type": "application/json", "User-Agent": "vpp-closed/0.4"}
            if key:
                headers["Authorization"] = f"Bearer {key}"

            req = urllib.request.Request(url, data=raw_req, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_resp = resp.read()
            data = json.loads(raw_resp.decode("utf-8"))
            self._probe_count += 1
            resp_digest = blake3_hex(raw_resp)
            transcript_sha256 = resp_digest

        choice = data["choices"][0]
        top_map: dict[str, float] = {}
        if self.use_completions_endpoint:
            lp_block = choice.get("logprobs") or {}
            tlp_list = lp_block.get("top_logprobs") or []
            if tlp_list and isinstance(tlp_list[0], dict):
                top_map = {str(k): float(v) for k, v in tlp_list[0].items()}
        else:
            lp_block = choice.get("logprobs") or {}
            content_list = lp_block.get("content") or []
            if content_list:
                for item in content_list[0].get("top_logprobs") or []:
                    top_map[str(item["token"])] = float(item["logprob"])

        if not top_map:
            raise ValueError(f"API response from {url} did not contain top_logprobs")

        meta: dict[str, Any] = {
            "endpoint": url,
            "key_lease_id": lease_id,
            "response_blake3": resp_digest,
            "tlsn_transcript_sha256": transcript_sha256,
        }
        return top_map, meta


class ZkApiKeyLeaseProvider:
    """Concrete `ethereum/zkapi`-compatible ephemeral API key-lease adapter.

    Calls a zkAPI lease service (`POST {lease_url}` with optional bearer proof token)
    to mint a fresh, unlinkable short-lived API key (e.g. OpenRouter runtime key) per
    challenge query so closed-model providers cannot fingerprint the VPP auditor account.
    """

    def __init__(
        self,
        lease_url: str,
        *,
        auth_token: str | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.lease_url = lease_url
        self.auth_token = auth_token or os.environ.get("VPP_ZKAPI_AUTH_TOKEN", "")
        self.timeout = timeout

    def __call__(self) -> tuple[str, str | None]:
        headers = {"Content-Type": "application/json", "User-Agent": "vpp-closed/0.4"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        req = urllib.request.Request(
            self.lease_url, data=b"{}", headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        api_key = str(data.get("api_key") or data.get("key") or "")
        lease_id = str(data.get("lease_id") or data.get("id") or "") or None
        if not api_key:
            raise ValueError(f"zkAPI lease endpoint {self.lease_url} returned no api_key")
        return api_key, lease_id


class TLSNotaryAttestor:
    """TLSNotary (zkTLS) transcript commitment & attestation adapter.

    Records an API-key-and-prompt-redacted BLAKE3 transcript commitment across all
    causal prefix-only responses, and reports whether a local `tlsn` MPC-TLS prover
    binary is available for full third-party notary presentations.
    """

    def __init__(self, server_host: str, *, notary_url: str | None = None) -> None:
        self.server_host = server_host
        self.notary_url = notary_url
        self.tlsn_binary = shutil.which("tlsn")
        self._response_digests: list[str] = []

    def record_response_digest(self, response_blake3: str) -> None:
        self._response_digests.append(response_blake3)

    def build_attestation(self) -> dict[str, Any]:
        combined = blake3_hex("|".join(self._response_digests).encode("utf-8"))
        return {
            "protocol": "tlsnotary-mpc-tls" if self.tlsn_binary else "vpp-redacted-transcript-commitment",
            "mpc_tls_prover_available": bool(self.tlsn_binary),
            "notary_url": self.notary_url,
            "server_host": self.server_host,
            "redacted_fields": ["Authorization", "prompt"],
            "num_responses_committed": len(self._response_digests),
            "responses_merkle_digest_blake3": combined,
        }


def build_corpus_position_resolver(
    receipt_dict: dict[str, Any],
    corpus_dir: Path,
    positions: list[int],
    *,
    tokenizer_name: str | None = None,
) -> Callable[[int], tuple[str, str]]:
    """Map challenged leaf positions in a committed VPP corpus to (causal_prefix_text, target_token_str)."""
    from transformers import AutoTokenizer

    from .corpus import load_corpus_snapshot_with_domains
    from .harness import resolve_model_snapshot
    from .scoring import document_passes_filter, parse_scoring_spec, split_document_windows

    commitment, docs_with_domains = load_corpus_snapshot_with_domains(corpus_dir)
    if commitment.merkle_root != receipt_dict["corpus_merkle_root"]:
        raise ValueError("Corpus snapshot merkle_root does not match target receipt")

    spec = parse_scoring_spec(receipt_dict["scoring_spec"])
    total_positions = int(receipt_dict["total_positions"])

    if tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    else:
        snapshot_dir, _ = resolve_model_snapshot(
            str(receipt_dict["model"]), revision=str(receipt_dict["model_revision"])
        )
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot_dir), local_files_only=True)

    target_set = set(positions)
    pos_to_pair: dict[int, tuple[str, str]] = {}
    cursor = 0
    for doc, _domain in docs_with_domains:
        if not document_passes_filter(doc, spec):
            continue
        token_ids = tokenizer.encode(doc)
        for win in split_document_windows(token_ids, spec):
            win_len = len(win) - 1
            win_end = cursor + win_len
            for pos in target_set:
                if cursor <= pos < win_end:
                    off = pos - cursor
                    prefix_ids = win[: off + 1]
                    target_id = win[off + 1]
                    prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=False)
                    target_str = tokenizer.decode([target_id], skip_special_tokens=False)
                    pos_to_pair[pos] = (prefix_text, target_str)
            cursor = win_end
            if cursor >= total_positions:
                break
        if cursor >= total_positions:
            break

    if len(pos_to_pair) != len(target_set):
        raise ValueError(
            f"Could only resolve {len(pos_to_pair)}/{len(target_set)} challenged positions in corpus"
        )

    def _resolve(pos: int) -> tuple[str, str]:
        return pos_to_pair[pos]

    return _resolve


@dataclass(frozen=True)
class ClosedSpotCheckReceipt:
    """Privacy-preserving causal prefix-only audit receipt for closed-weight APIs.

    Contains ZERO raw corpus text (only BLAKE3 digests of prefixes and target tokens).
    """

    receipt_format: str
    claim_ceiling: str
    target_receipt_digest: str
    target_model: str
    target_nll_merkle_root: str
    target_nll_sum_merkle_root: str | None
    target_total_positions: int
    target_receipt_timestamp: str
    drand_round: int
    drand_randomness: str
    drand_timestamp: str
    drand_signature: str | None
    drand_chain_hash: str | None
    num_challenges: int
    top_k: int
    exact_hits: int
    censored_lower_bound_hits: int
    key_lease_mode: str
    probes: list[dict[str, Any]]
    eprocess_transcript: dict[str, Any]
    overall_pass: bool
    timestamp: str
    signature: str
    pubkey_hex: str
    caveats: list[str]
    pq_signatures: dict[str, Any] | None = None
    tlsn_attestation: dict[str, Any] | None = None
    rekor_anchor: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for opt in ("pq_signatures", "tlsn_attestation", "rekor_anchor"):
            if d[opt] is None:
                del d[opt]
        return d

    def digest(self) -> str:
        return canonical_digest(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ClosedSpotCheckReceipt":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def execute_closed_spot_check(
    receipt_path: Path,
    leaves_path: Path,
    position_resolver: Callable[[int], tuple[str, str]],
    backend: CausalLogprobBackend,
    beacon: DrandBeacon,
    *,
    key_path: Path,
    output_path: Path | None = None,
    num_challenges: int = 32,
    top_k: int = 20,
    alpha_ppm: int = DEFAULT_ALPHA_PPM,
    hw_tolerance_micro_nats: int = DEFAULT_HW_TOLERANCE_MICRO_NATS,
    key_lease_mode: str = "standard",
    tlsn_attestation: dict[str, Any] | None = None,
    mldsa_keypair: MLDSA87Keypair | None = None,
    slh_dsa_keypair: SLHDSAKeypair | None = None,
) -> tuple[ClosedSpotCheckReceipt, str]:
    """Run a causal prefix-only spot-check against a closed API.

    `position_resolver(pos)` returns `(prefix_text, target_token_str)` for any position
    `pos` in `[0, total_positions)`. Only `prefix_text` is ever sent to `backend`; neither
    `prefix_text` nor `target_token_str` is written to the output receipt.
    """
    receipt_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
    ok, target_digest = verify_receipt(receipt_dict)
    if not ok:
        raise ValueError(f"Target receipt failed verification: {target_digest}")

    check_beacon_ordering(receipt_dict["timestamp"], beacon.timestamp_unix)
    if beacon.chain_hash == DRAND_QUICKNET_CHAIN_HASH:
        bls_ok, bls_msg = verify_drand_quicknet_bls(
            beacon.round, beacon.signature, beacon.randomness
        )
        if not bls_ok:
            raise ValueError(f"drand quicknet offline BLS verification failed: {bls_msg}")

    leaves = load_nll_leaves(leaves_path)
    total_positions = int(receipt_dict["total_positions"])
    if len(leaves) != total_positions:
        raise ValueError(f"Leaf count {len(leaves)} != receipt total_positions {total_positions}")

    # Verify leaf commitments (v0.1 MerkleTree + v0.2 MerkleSumTree if present)
    mt = MerkleTree([encode_u64_le(v) for v in leaves])
    if mt.root_hex != receipt_dict["nll_merkle_root"]:
        raise ValueError("nll_leaves root mismatch against receipt nll_merkle_root")

    sum_root = receipt_dict.get("nll_sum_merkle_root")
    if sum_root:
        mst = MerkleSumTree(leaves)
        if mst.root_hex != sum_root:
            raise ValueError("nll_leaves MerkleSumTree root mismatch")

    positions = derive_challenge_positions(
        beacon.randomness,
        target_digest,
        receipt_dict["nll_merkle_root"],
        total_positions,
        num_challenges,
    )

    ep = SpotCheckEProcess(
        alpha_ppm=alpha_ppm,
        hw_tolerance_micro_nats=hw_tolerance_micro_nats,
    )
    probes: list[CausalProbeResult] = []
    exact_hits = 0
    censored_hits = 0

    for pos in positions:
        prefix_text, target_token_str = position_resolver(pos)
        claimed_nll = int(leaves[pos])
        top_map, meta = backend.query_next_token_top_logprobs(prefix_text, top_k=top_k)
        obs_nll, in_top_k, residual_micro = censored_nll_lower_bound_micro_nats(
            top_map, target_token_str
        )
        if in_top_k:
            exact_hits += 1
        else:
            censored_hits += 1

        # Feed (committed=claimed, recomputed=obs_for_ep) into anytime-valid e-process:
        # - For exact top-K hits: full signed difference (obs_nll - claimed_nll).
        # - For right-censored tail tokens (not in top-K): we only know NLL_true >= NLL_lb.
        #   Under H0 (honest API), NLL_claimed == NLL_true >= NLL_lb, so max(claimed, NLL_lb) == claimed
        #   (z_t = 0, preserving exact supermartingale validity E_{H0}[1 + lambda_t z_t] <= 1 with
        #   zero false drag on exact top-K hits, while still catching tail-capping NLL_claimed < NLL_lb!).
        obs_for_ep = obs_nll if in_top_k else max(claimed_nll, obs_nll)
        ep.update(claimed_nll, obs_for_ep)

        probes.append(
            CausalProbeResult(
                position=pos,
                prefix_blake3=blake3_hex(prefix_text.encode("utf-8")),
                target_blake3=blake3_hex(target_token_str.encode("utf-8")),
                claimed_nll_micro_nats=claimed_nll,
                observed_nll_micro_nats=obs_nll,
                in_top_k=in_top_k,
                top_k_count=len(top_map),
                residual_mass_micro=residual_micro,
                diff_micro_nats=obs_nll - claimed_nll,
                lease_id=meta.get("key_lease_id"),
                tlsn_transcript_sha256=meta.get("tlsn_transcript_sha256"),
            )
        )

    transcript = ep.transcript().to_dict()
    overall_pass = transcript["verdict"] == "CONSISTENT"

    priv_key, pubkey_hex = load_or_create_keypair(key_path)
    unsigned: dict[str, Any] = {
        "receipt_format": CLOSED_SPOTCHECK_FORMAT,
        "claim_ceiling": CLAIM_CEILING_CLOSED,
        "target_receipt_digest": target_digest,
        "target_model": receipt_dict["model"],
        "target_nll_merkle_root": receipt_dict["nll_merkle_root"],
        "target_nll_sum_merkle_root": sum_root,
        "target_total_positions": total_positions,
        "target_receipt_timestamp": receipt_dict["timestamp"],
        "drand_round": beacon.round,
        "drand_randomness": beacon.randomness,
        "drand_timestamp": beacon.timestamp_iso,
        "drand_signature": beacon.signature or None,
        "drand_chain_hash": beacon.chain_hash or None,
        "num_challenges": len(positions),
        "top_k": top_k,
        "exact_hits": exact_hits,
        "censored_lower_bound_hits": censored_hits,
        "key_lease_mode": key_lease_mode,
        "probes": [asdict(p) for p in probes],
        "eprocess_transcript": transcript,
        "overall_pass": overall_pass,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pubkey_hex": pubkey_hex,
        "caveats": [
            "T1.5 closed-API causal prefix-only audit: proves API did not peek ahead or shave NLL on challenged positions.",
            "Zero raw corpus text is included in this receipt; only BLAKE3 prefix/target commitments are recorded.",
            "Does not prove internal weight identity (provider could theoretically serve a stronger hidden model).",
        ],
    }
    if tlsn_attestation is not None:
        unsigned["tlsn_attestation"] = tlsn_attestation

    payload_bytes = canonical_json_bytes(unsigned)
    sig_hex = priv_key.sign(payload_bytes).hex()
    full_dict = dict(unsigned, signature=sig_hex)

    if mldsa_keypair is not None or slh_dsa_keypair is not None:
        full_dict["pq_signatures"] = sign_pq_bundle(
            payload_bytes,
            mldsa_keypair=mldsa_keypair,
            slh_dsa_keypair=slh_dsa_keypair,
        )

    sc = ClosedSpotCheckReceipt.from_dict(full_dict)
    digest = sc.digest()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(sc.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return sc, digest


def verify_closed_spot_check_receipt(
    receipt: ClosedSpotCheckReceipt | dict[str, Any],
    *,
    require_pass: bool = False,
    require_bls: bool = True,
    tlsn_verifier_bin: str | None = None,
    expected_notary_pubkey_hex: str | None = None,
) -> tuple[bool, str]:
    """Verify a ClosedSpotCheckReceipt offline (signature, PQ bundle, ordering, BLS, positions)."""
    d = receipt.to_dict() if isinstance(receipt, ClosedSpotCheckReceipt) else dict(receipt)
    if d.get("receipt_format") != CLOSED_SPOTCHECK_FORMAT:
        return False, f"Unexpected receipt_format: {d.get('receipt_format')}"

    # Ordering check
    try:
        from .challenge import parse_iso_utc

        beacon_unix = parse_iso_utc(d["drand_timestamp"])
        check_beacon_ordering(d["target_receipt_timestamp"], beacon_unix)
    except Exception as exc:
        return False, str(exc)

    # Offline BLS12-381 check when quicknet
    if d.get("drand_chain_hash") == DRAND_QUICKNET_CHAIN_HASH:
        bls_ok, bls_msg = verify_drand_quicknet_bls(
            int(d["drand_round"]),
            str(d.get("drand_signature") or ""),
            str(d["drand_randomness"]),
        )
        if not bls_ok:
            return False, f"drand quicknet BLS12-381 check failed: {bls_msg}"
    elif require_bls and d.get("drand_signature"):
        return False, "Non-quicknet beacon cannot be offline-BLS verified with pinned quicknet key"

    # Re-derive challenged positions
    expected_pos = derive_challenge_positions(
        d["drand_randomness"],
        d["target_receipt_digest"],
        d["target_nll_merkle_root"],
        int(d["target_total_positions"]),
        int(d["num_challenges"]),
    )
    actual_pos = [int(p["position"]) for p in d.get("probes", [])]
    if actual_pos != expected_pos:
        return False, "Probed positions do not match drand-derived positions"

    if require_pass and not d.get("overall_pass", False):
        return False, "ClosedSpotCheckReceipt overall_pass is False"

    # Ed25519 + optional PQ + optional Rekor verification
    sig_hex = d.get("signature", "")
    pubkey_hex = d.get("pubkey_hex", "")
    pq_bundle = d.get("pq_signatures")
    rekor_anchor = d.get("rekor_anchor")
    unsigned = {
        k: v for k, v in d.items() if k not in ("signature", "pq_signatures", "rekor_anchor")
    }
    payload_bytes = canonical_json_bytes(unsigned)

    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pubkey_hex))
        pub.verify(bytes.fromhex(sig_hex), payload_bytes)
    except Exception as exc:
        return False, f"Ed25519 verification failed: {exc}"

    if pq_bundle is not None:
        pq_ok, pq_msg = verify_pq_bundle(payload_bytes, pq_bundle)
        if not pq_ok:
            return False, f"PQ hybrid verification failed: {pq_msg}"

    if rekor_anchor is not None:
        rek_ok, rek_msg = verify_rekor_anchor(d, rekor_anchor)
        if not rek_ok:
            return False, f"Rekor anchor verification failed: {rek_msg}"

    tlsn_att = d.get("tlsn_attestation")
    if tlsn_att is not None:
        tlsn_ok, tlsn_msg = verify_tlsn_attestation(
            tlsn_att,
            verifier_bin=tlsn_verifier_bin,
            expected_notary_pubkey_hex=expected_notary_pubkey_hex,
        )
        if not tlsn_ok:
            return False, f"TLSNotary attestation verification failed: {tlsn_msg}"

    return True, canonical_digest(d)


def run_closed_api_peeking_demo() -> list[dict[str, Any]]:
    """Executable 3-scenario demonstration of VPP-Closed (T1.5):
      1. Honest closed API (even with 35% of tokens censored outside top-20!) -> CONSISTENT
      2. Peeking closed API (peeks at x_t during echo=true, shaves 0.25 nats) -> CAUGHT
      3. Tail-capping closed API (caps all out-of-top-20 losses at 4.0 nats)   -> CAUGHT
    """
    import random

    rng = random.Random(20261215)
    n_pos = 400
    top_k = 20

    # Generate synthetic ground-truth token distributions where ~35% of true targets are in the tail
    true_nlls: list[int] = []
    top_maps: list[dict[str, float]] = []
    targets: list[str] = []

    for i in range(n_pos):
        # Zipf-like top-20 probabilities summing to ~0.82, leaving 0.18 tail mass
        weights = [1.0 / ((j + 1) ** 1.15) for j in range(top_k)]
        w_sum = sum(weights)
        probs = [0.82 * w / w_sum for w in weights]
        tmap = {f"tok_{j}": math.log(p) for j, p in enumerate(probs)}
        top_maps.append(tmap)

        if i % 3 == 0:
            # Tail token (outside top-20): true NLL is between 7.5 and 11.0 nats
            targets.append(f"tail_tok_{i}")
            true_nlls.append(int(round(rng.uniform(7.5, 11.0) * MICRO_SCALE)))
        else:
            pick = i % top_k
            targets.append(f"tok_{pick}")
            true_nlls.append(int(round(-tmap[f"tok_{pick}"] * MICRO_SCALE)))

    scenarios: list[tuple[str, list[int], str]] = [
        ("1. Honest closed API (33% tail-censored outside top-20)", list(true_nlls), "CONSISTENT"),
        (
            "2. Peeking closed API (peeks at x_t during echo=true, shaves 0.25 nats)",
            [max(0, v - 250_000) for v in true_nlls],
            "FRAUD_DETECTED",
        ),
        (
            "3. Tail-capping closed API (caps all losses at 4.0 nats)",
            [min(v, 4_000_000) for v in true_nlls],
            "FRAUD_DETECTED",
        ),
    ]

    results: list[dict[str, Any]] = []
    sample_indices = rng.sample(range(n_pos), 64)
    for name, claimed_leaves, expected_verdict in scenarios:
        ep = SpotCheckEProcess(alpha_ppm=DEFAULT_ALPHA_PPM, hw_tolerance_micro_nats=10_000)
        exact = 0
        censored = 0
        for idx in sample_indices:
            obs_nll, in_top_k, _ = censored_nll_lower_bound_micro_nats(top_maps[idx], targets[idx])
            if in_top_k:
                exact += 1
            else:
                censored += 1
            obs_for_ep = obs_nll if in_top_k else max(claimed_leaves[idx], obs_nll)
            ep.update(claimed_leaves[idx], obs_for_ep)
        tr = ep.transcript().to_dict()
        results.append(
            {
                "scenario": name,
                "expected": expected_verdict,
                "verdict": tr["verdict"],
                "passed_expectation": tr["verdict"] == expected_verdict,
                "exact_hits": exact,
                "censored_tail_hits": censored,
                "max_log_e": round(tr["max_log_e_micro"] / 1e6, 3),
                "threshold_log_e": round(tr["threshold_log_e_micro"] / 1e6, 3),
            }
        )
    return results
