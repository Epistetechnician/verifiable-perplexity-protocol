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
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from .canon import blake3_hex, canonical_json_bytes, package_content_hash
from .corpus import CorpusCommitment, load_corpus_snapshot
from .leaves import save_nll_leaves
from .merkle import MerkleTree, encode_u64_le
from .receipts import (
    CLAIM_CEILING,
    RECEIPT_FORMAT,
    VPPReceipt,
    load_or_create_keypair,
    read_chain_head,
    save_receipt,
    sign_receipt,
    utc_now_iso,
    write_chain_head,
)
from .scoring import (
    ScoringSpec,
    aggregate_metrics,
    compute_window_nlls_micro_nats,
    compute_window_scored_utf8_bytes,
    split_document_windows,
)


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
    except Exception:
        pass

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


def _select_device_and_dtype(device_str: str | None) -> tuple[torch.device, torch.dtype]:
    if device_str:
        dev = torch.device(device_str)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    if dev.type == "cuda":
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
    spec: ScoringSpec | None = None,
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
    scoring_spec = spec or ScoringSpec()
    commitment, docs = load_corpus_snapshot(corpus_dir)

    if commitment.scoring_spec_hash != scoring_spec.spec_hash():
        raise ValueError(
            f"ScoringSpec hash mismatch: corpus={commitment.scoring_spec_hash}, harness={scoring_spec.spec_hash()}"
        )

    dev, dtype = _select_device_and_dtype(device)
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

    full_window_batch: list[list[int]] = []

    def _flush_full_batch() -> None:
        nonlocal total_utf8_bytes, windows_evaluated
        if not full_window_batch:
            return
        input_tensor = torch.tensor(full_window_batch, dtype=torch.long, device=dev)
        with torch.no_grad():
            outputs = model(input_ids=input_tensor)
            logits = outputs.logits  # (B, L, V)
        for i, win in enumerate(full_window_batch):
            win_nlls = compute_window_nlls_micro_nats(logits[i], input_tensor[i])
            all_nlls_micro.extend(win_nlls)
            total_utf8_bytes += compute_window_scored_utf8_bytes(tokenizer, win)
            windows_evaluated += 1
        full_window_batch.clear()

    def _run_single_window(win: list[int]) -> None:
        nonlocal total_utf8_bytes, windows_evaluated
        input_tensor = torch.tensor([win], dtype=torch.long, device=dev)
        with torch.no_grad():
            outputs = model(input_ids=input_tensor)
            logits = outputs.logits[0]  # (L, V)
        win_nlls = compute_window_nlls_micro_nats(logits, input_tensor[0])
        all_nlls_micro.extend(win_nlls)
        total_utf8_bytes += compute_window_scored_utf8_bytes(tokenizer, win)
        windows_evaluated += 1

    eff_batch = max(1, batch_size) if dev.type == "cuda" else 1

    reached_cap = False
    for doc in docs:
        token_ids = tokenizer.encode(doc)
        windows = split_document_windows(token_ids, scoring_spec)
        if not windows:
            continue
        docs_evaluated += 1
        for win in windows:
            if len(win) == scoring_spec.context_len:
                full_window_batch.append(win)
                if len(full_window_batch) >= eff_batch:
                    _flush_full_batch()
            else:
                _flush_full_batch()
                _run_single_window(win)

            if max_positions is not None and (len(all_nlls_micro) + sum(len(w) - 1 for w in full_window_batch)) >= max_positions:
                _flush_full_batch()
                reached_cap = True
                break
        if reached_cap:
            break

    _flush_full_batch()

    # Release model memory before building Merkle tree
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    total_positions = len(all_nlls_micro)
    total_nll_micro_nats = sum(all_nlls_micro)
    metrics = aggregate_metrics(total_nll_micro_nats, total_positions, total_utf8_bytes)

    leaves = [encode_u64_le(v) for v in all_nlls_micro]
    nll_tree = MerkleTree(leaves)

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

    wall_clock_seconds = max(1, int(round(time.perf_counter() - t0)))
    priv_key, pubkey_hex = load_or_create_keypair(key_path)
    prev_digest = read_chain_head(chain_head_path) if chain_head_path else None

    caveats = [
        "v0.1 uses an Ed25519 dev signing key; ML-DSA-87 PQ signatures are future work.",
        "No TEE attestation (T2) or Circle-STARK spot-check proofs (T3) in v0.1.",
        f"tokenizer_bos_added={bos_added}; model_dtype={str(dtype).replace('torch.', '')}.",
        commitment.contamination_note,
    ]
    if reached_cap and max_positions is not None:
        caveats.append(
            f"Evaluation stopped at position cap ({total_positions} >= {max_positions} positions, {docs_evaluated}/{commitment.document_count} docs)."
        )
    caveats.extend(extra_caveats)

    unsigned_fields: dict[str, Any] = {
        "receipt_format": RECEIPT_FORMAT,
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

    receipt = sign_receipt(unsigned_fields, priv_key, pubkey_hex)
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt_digest = save_receipt(receipt, output_dir / "receipt.json")

    if chain_head_path is not None:
        write_chain_head(chain_head_path, receipt_digest)

    proofs_path = output_dir / "nll_proofs.json"
    proofs_path.write_text(
        json.dumps(
            {
                "nll_merkle_root": nll_tree.root_hex,
                "total_positions": total_positions,
                "bos_added": bos_added,
                "documents_evaluated": docs_evaluated,
                "windows_evaluated": windows_evaluated,
                "sample_proofs": sample_proofs,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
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
