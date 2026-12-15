"""Forward-only HuggingFace Transformers evaluation harness for VPP T1.

Evaluates open-weight causal language models on a hash-committed offline corpus
snapshot, builds the per-position NLL BLAKE3 Merkle tree, and emits a signed,
hash-chained VPPReceipt plus sample Merkle inclusion proofs.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from .canon import blake3_hex, canonical_json_bytes, package_content_hash
from .corpus import load_corpus_snapshot_with_domains
from .leaves import save_nll_leaves
from .merkle import MerkleSumTree, MerkleTree, encode_u64_le
from .receipts import (
    CLAIM_CEILING,
    RECEIPT_FORMAT,
    RECEIPT_FORMAT_V02,
    VPPReceipt,
    load_or_create_keypair,
    read_chain_head,
    save_receipt,
    sign_receipt,
    utc_now_iso,
    write_chain_head,
)
from .scoring import (
    AnyScoringSpec,
    ScoringSpec,
    ScoringSpecV02,
    aggregate_metrics,
    compute_window_nlls_micro_nats,
    compute_window_scored_utf8_bytes,
    document_passes_filter,
    split_document_windows,
)

# Synthetic high-entropy hex canaries should have BPB >= 2.5 bits/byte on uncontaminated models
CANARY_BPB_FLOOR_MICRO = 2_500_000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_model_snapshot(model_id: str, revision: str | None = None) -> tuple[Path, str]:
    """Download/locate model files locally without using any HF auth token.

    Returns (snapshot_dir, resolved_commit_sha).
    """
    from huggingface_hub.errors import IncompleteSnapshotError

    ignore = ["*.msgpack", "*.h5", "*.ot", "flax_*", "tf_*", "*.onnx"]
    local_dir: Path | None = None
    try:
        local_dir = Path(
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                token=False,
                local_files_only=True,
                ignore_patterns=ignore,
            )
        )
    except IncompleteSnapshotError as exc:
        cand = Path(exc.snapshot_path) if getattr(exc, "snapshot_path", None) else None
        if cand and cand.exists() and (list(cand.glob("*.safetensors")) or list(cand.glob("pytorch_model*.bin"))):
            local_dir = cand
    except Exception as exc:
        print(f"[vpp] offline cache lookup skipped ({type(exc).__name__}); falling back to Hub download", flush=True)

    if local_dir is None:
        local_dir = Path(
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                token=False,
                ignore_patterns=ignore,
            )
        )
    # HF cache layout: .../snapshots/<commit_sha>
    resolved_sha = local_dir.name if len(local_dir.name) == 40 else (revision or "unknown")
    return local_dir, resolved_sha


def compute_weights_sha256(snapshot_dir: Path) -> str:
    """Compute SHA-256 over sorted safetensors (or pytorch_model*.bin) file hashes."""
    weight_files = sorted(snapshot_dir.glob("*.safetensors"))
    if not weight_files:
        weight_files = sorted(snapshot_dir.glob("pytorch_model*.bin"))
    if not weight_files:
        weight_files = sorted(snapshot_dir.glob("*.bin"))
    if not weight_files:
        raise FileNotFoundError(f"No weight files found in {snapshot_dir}")

    combined = hashlib.sha256()
    for wf in weight_files:
        file_hash = _sha256_file(wf)
        combined.update(f"{wf.name}:{file_hash}\n".encode("utf-8"))
    return combined.hexdigest()


def compute_tokenizer_hash(snapshot_dir: Path, tokenizer: Any) -> str:
    """Compute BLAKE3 of tokenizer.json bytes (fallback: canonical vocab/config)."""
    tok_json = snapshot_dir / "tokenizer.json"
    if tok_json.exists():
        return blake3_hex(tok_json.read_bytes())
    fallback = {
        "vocab_size": int(getattr(tokenizer, "vocab_size", 0)),
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "name_or_path": str(getattr(tokenizer, "name_or_path", "")),
    }
    return blake3_hex(canonical_json_bytes(fallback))


def detect_bos_added(tokenizer: Any) -> bool:
    """Return True if tokenizer.encode() prepends bos_token_id by default."""
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        return False
    ids_default = tokenizer.encode("hello world")
    ids_no_special = tokenizer.encode("hello world", add_special_tokens=False)
    return (
        len(ids_default) == len(ids_no_special) + 1
        and ids_default[0] == bos_id
        and ids_default[1:] == ids_no_special
    )


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__")


@dataclass
class EvalResult:
    receipt: VPPReceipt
    receipt_digest: str
    bos_added: bool
    documents_evaluated: int
    windows_evaluated: int
    sample_proofs: list[dict[str, Any]]


def collect_env_versions(dev: torch.device) -> dict[str, Any]:
    """Collect exact resolved runtime versions for v0.2 receipt reproducibility."""
    cuda_ver = torch.version.cuda if hasattr(torch, "version") else None
    gpu_name = (
        torch.cuda.get_device_name(0)
        if dev.type == "cuda" and torch.cuda.is_available()
        else dev.type
    )
    return {
        "cuda": f"{cuda_ver}" if cuda_ver else "none",
        "gpu_name": f"{gpu_name}",
        "python": f"{platform.python_version()}",
        "torch": f"{torch.__version__}",
        "transformers": f"{transformers.__version__}",
    }


def _resolve_dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype in ScoringSpec: {name}")
    return mapping[name]


def _select_device_and_dtype(
    device_str: str | None,
    pinned_dtype: str | None = None,
) -> tuple[torch.device, torch.dtype]:
    if device_str:
        dev = torch.device(device_str)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    if pinned_dtype is not None:
        dtype = _resolve_dtype_from_name(pinned_dtype)
    elif dev.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    return dev, dtype


def evaluate_model_on_corpus(
    model_id: str,
    corpus_dir: Path,
    *,
    output_dir: Path,
    key_path: Path,
    chain_head_path: Path | None = None,
    spec: AnyScoringSpec | None = None,
    hardware: str | None = None,
    device: str | None = None,
    batch_size: int = 4,
    max_positions: int | None = None,
    revision: str | None = None,
    extra_caveats: Sequence[str] = (),
    dump_leaves: bool = False,
) -> EvalResult:
    """Run forward-only VPP T1 evaluation and emit signed receipt + sample Merkle proofs."""
    t0 = time.perf_counter()
    scoring_spec: AnyScoringSpec = spec or ScoringSpec()
    is_v02 = isinstance(scoring_spec, ScoringSpecV02)
    commitment, docs_with_domains = load_corpus_snapshot_with_domains(corpus_dir)

    if commitment.scoring_spec_hash != scoring_spec.spec_hash():
        raise ValueError(
            f"ScoringSpec hash mismatch: corpus={commitment.scoring_spec_hash}, harness={scoring_spec.spec_hash()}"
        )

    dev, dtype = _select_device_and_dtype(
        device,
        pinned_dtype=scoring_spec.dtype if is_v02 else None,
    )
    hw_label = hardware or f"{platform.system().lower()}-{platform.machine().lower()}-{dev.type}"

    snapshot_dir, resolved_sha = resolve_model_snapshot(model_id, revision=revision)
    weights_sha256 = compute_weights_sha256(snapshot_dir)

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_dir), local_files_only=True)
    tokenizer_hash = compute_tokenizer_hash(snapshot_dir, tokenizer)
    bos_added = detect_bos_added(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot_dir),
        local_files_only=True,
        torch_dtype=dtype,
    )
    model.eval()
    model.to(dev)

    all_nlls_micro: list[int] = []
    total_utf8_bytes = 0
    docs_evaluated = 0
    windows_evaluated = 0
    domain_accum: dict[str, list[int]] = {}  # domain -> [nll_sum, positions, utf8_bytes]

    full_window_batch: list[tuple[list[int], str]] = []

    def _record_window(win: list[int], domain: str, win_nlls: list[int]) -> None:
        nonlocal total_utf8_bytes, windows_evaluated
        all_nlls_micro.extend(win_nlls)
        win_bytes = compute_window_scored_utf8_bytes(
            tokenizer, win, skip_special_tokens=is_v02
        )
        total_utf8_bytes += win_bytes
        windows_evaluated += 1
        if is_v02:
            acc = domain_accum.setdefault(domain, [0, 0, 0])
            acc[0] += sum(win_nlls)
            acc[1] += len(win_nlls)
            acc[2] += win_bytes

    def _flush_full_batch() -> None:
        if not full_window_batch:
            return
        wins_only = [w for w, _ in full_window_batch]
        input_tensor = torch.tensor(wins_only, dtype=torch.long, device=dev)
        with torch.no_grad():
            outputs = model(input_ids=input_tensor)
            logits = outputs.logits  # (B, L, V)
        for i, (win, domain) in enumerate(full_window_batch):
            win_nlls = compute_window_nlls_micro_nats(logits[i], input_tensor[i])
            _record_window(win, domain, win_nlls)
        full_window_batch.clear()

    def _run_single_window(win: list[int], domain: str) -> None:
        input_tensor = torch.tensor([win], dtype=torch.long, device=dev)
        with torch.no_grad():
            outputs = model(input_ids=input_tensor)
            logits = outputs.logits[0]  # (L, V)
        win_nlls = compute_window_nlls_micro_nats(logits, input_tensor[0])
        _record_window(win, domain, win_nlls)

    eff_batch = max(1, batch_size) if dev.type == "cuda" else 1

    reached_cap = False
    for doc, domain in docs_with_domains:
        if not document_passes_filter(doc, scoring_spec):
            continue
        token_ids = tokenizer.encode(doc)
        windows = split_document_windows(token_ids, scoring_spec)
        if not windows:
            continue
        docs_evaluated += 1
        for win in windows:
            if len(win) == scoring_spec.context_len:
                full_window_batch.append((win, domain))
                if len(full_window_batch) >= eff_batch:
                    _flush_full_batch()
            else:
                _flush_full_batch()
                _run_single_window(win, domain)

            if max_positions is not None and (
                len(all_nlls_micro) + sum(len(w) - 1 for w, _ in full_window_batch)
            ) >= max_positions:
                _flush_full_batch()
                reached_cap = True
                break
        if reached_cap:
            break

    _flush_full_batch()

    # Release model memory before building Merkle trees
    model = None
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    total_positions = len(all_nlls_micro)
    total_nll_micro_nats = sum(all_nlls_micro)
    metrics = aggregate_metrics(total_nll_micro_nats, total_positions, total_utf8_bytes)

    leaves = [encode_u64_le(v) for v in all_nlls_micro]
    nll_tree = MerkleTree(leaves)
    nll_sum_tree = MerkleSumTree(all_nlls_micro) if is_v02 else None

    # Generate spot-check sample inclusion proofs (first, middle, last)
    sample_indices = sorted({0, total_positions // 2, total_positions - 1})
    sample_proofs = [
        {
            "position": idx,
            "nll_micro_nats": all_nlls_micro[idx],
            "proof": nll_tree.prove(idx).to_dict(),
        }
        for idx in sample_indices
    ]
    sample_sum_proofs = (
        [
            {
                "position": idx,
                "nll_micro_nats": all_nlls_micro[idx],
                "sum_proof": nll_sum_tree.prove(idx).to_dict(),
            }
            for idx in sample_indices
        ]
        if nll_sum_tree is not None
        else None
    )

    domain_metrics_dict: dict[str, Any] | None = None
    canary_audit_dict: dict[str, Any] | None = None
    if is_v02 and domain_accum:
        domain_metrics_dict = {}
        for dom, (d_nll, d_pos, d_bytes) in sorted(domain_accum.items()):
            if d_pos > 0 and d_bytes > 0:
                dm = aggregate_metrics(d_nll, d_pos, d_bytes)
                domain_metrics_dict[dom] = {
                    "bits_per_byte_micro": dm.bits_per_byte_micro,
                    "mean_nll_per_token_micro_nats": dm.mean_nll_per_token_micro_nats,
                    "total_positions": dm.total_positions,
                    "total_utf8_bytes": dm.total_utf8_bytes,
                }
        if "canary" in domain_metrics_dict:
            cbpb = domain_metrics_dict["canary"]["bits_per_byte_micro"]
            canary_audit_dict = {
                "canary_bits_per_byte_micro": cbpb,
                "canary_positions": domain_metrics_dict["canary"]["total_positions"],
                "entropy_floor_bpb_micro": CANARY_BPB_FLOOR_MICRO,
                "status": "CLEAN" if cbpb >= CANARY_BPB_FLOOR_MICRO else "CONTAMINATION_SUSPECTED",
            }

    wall_clock_seconds = max(1, int(round(time.perf_counter() - t0)))
    priv_key, pubkey_hex = load_or_create_keypair(key_path)
    prev_digest = read_chain_head(chain_head_path) if chain_head_path else None

    caveats = [
        "Uses an Ed25519 dev signing key; ML-DSA-87 PQ signatures are future work.",
        "No TEE attestation (T2) or Circle-STARK spot-check proofs (T3) in T1 harness.",
        f"tokenizer_bos_added={bos_added}; model_dtype={str(dtype).replace('torch.', '')}.",
        commitment.contamination_note,
    ]
    if reached_cap and max_positions is not None:
        caveats.append(
            f"Evaluation stopped at position cap ({total_positions} >= {max_positions} positions, {docs_evaluated}/{commitment.document_count} docs)."
        )
    caveats.extend(extra_caveats)

    unsigned_fields: dict[str, Any] = {
        "receipt_format": RECEIPT_FORMAT_V02 if is_v02 else RECEIPT_FORMAT,
        "corpus_merkle_root": commitment.merkle_root,
        "corpus_commitment": commitment.to_dict(),
        "scoring_spec_hash": scoring_spec.spec_hash(),
        "scoring_spec": scoring_spec.to_dict(),
        "model": model_id,
        "model_revision": resolved_sha,
        "model_weights_sha256": weights_sha256,
        "tokenizer_hash": tokenizer_hash,
        "harness_version": package_content_hash(),
        "nll_merkle_root": nll_tree.root_hex,
        "total_positions": metrics.total_positions,
        "total_utf8_bytes": metrics.total_utf8_bytes,
        "total_nll_micro_nats": metrics.total_nll_micro_nats,
        "bits_per_byte_micro": metrics.bits_per_byte_micro,
        "mean_nll_per_token_micro_nats": metrics.mean_nll_per_token_micro_nats,
        "wall_clock_seconds": wall_clock_seconds,
        "hardware": hw_label,
        "timestamp": utc_now_iso(),
        "prev_receipt_digest": prev_digest,
        "claim_ceiling": CLAIM_CEILING,
        "caveats": caveats,
    }
    if is_v02 and nll_sum_tree is not None:
        unsigned_fields["nll_sum_merkle_root"] = nll_sum_tree.root_hex
        unsigned_fields["env_versions"] = collect_env_versions(dev)
        if domain_metrics_dict is not None:
            unsigned_fields["domain_metrics"] = domain_metrics_dict
        if canary_audit_dict is not None:
            unsigned_fields["canary_audit"] = canary_audit_dict

    receipt = sign_receipt(unsigned_fields, priv_key, pubkey_hex)
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt_digest = save_receipt(receipt, output_dir / "receipt.json")

    if chain_head_path is not None:
        write_chain_head(chain_head_path, receipt_digest)

    proofs_payload: dict[str, Any] = {
        "nll_merkle_root": nll_tree.root_hex,
        "total_positions": total_positions,
        "bos_added": bos_added,
        "documents_evaluated": docs_evaluated,
        "windows_evaluated": windows_evaluated,
        "sample_proofs": sample_proofs,
    }
    if is_v02 and nll_sum_tree is not None and sample_sum_proofs is not None:
        proofs_payload["nll_sum_merkle_root"] = nll_sum_tree.root_hex
        proofs_payload["total_nll_micro_nats"] = total_nll_micro_nats
        proofs_payload["sample_sum_proofs"] = sample_sum_proofs

    proofs_path = output_dir / "nll_proofs.json"
    proofs_path.write_text(
        json.dumps(proofs_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if dump_leaves:
        save_nll_leaves(all_nlls_micro, output_dir)

    return EvalResult(
        receipt=receipt,
        receipt_digest=receipt_digest,
        bos_added=bos_added,
        documents_evaluated=docs_evaluated,
        windows_evaluated=windows_evaluated,
        sample_proofs=sample_proofs,
    )
