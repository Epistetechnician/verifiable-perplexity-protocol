"""Corpus snapshot construction and BLAKE3 Merkle commitment for VPP.

Streams documents in deterministic order from a timestamped Common Crawl
snapshot (default: HuggingFaceFW/fineweb, newest CC-MAIN-* config), canonicalizes
each document (UTF-8, NFC normalization, strip trailing whitespace only),
computes per-document BLAKE3 digests, and commits them in a Merkle tree.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from .canon import blake3_bytes
from .merkle import MerkleTree
from .scoring import AnyScoringSpec, ScoringSpec, ScoringSpecV02

DEFAULT_DATASET = "HuggingFaceFW/fineweb"
DEFAULT_CONFIG = "CC-MAIN-2025-26"
DEFAULT_SPLIT = "train"
DEFAULT_TARGET_NON_WS_CHARS = 4_000_000

_WS_RE = re.compile(r"\s+")

DEFAULT_CONTAMINATION_NOTE = (
    "Common Crawl snapshots may re-crawl evergreen web pages that existed prior "
    "to the crawl freeze date; temporal separation is strong for new content "
    "published after model training cutoffs but does not guarantee zero overlap "
    "with older unchanged pages."
)


def canonicalize_document(text: str) -> str:
    """Canonicalize a document: Unicode NFC normalization, strip trailing whitespace only."""
    return unicodedata.normalize("NFC", text).rstrip()


def count_non_whitespace_chars(text: str) -> int:
    return len(_WS_RE.sub("", text))


@dataclass(frozen=True)
class CorpusCommitment:
    snapshot_date: str
    dataset: str
    dataset_config: str
    dataset_revision: str
    document_count: int
    byte_count: int
    merkle_root: str
    scoring_spec_hash: str
    contamination_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CorpusCommitment":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def _infer_crawl_date(config_name: str) -> str:
    """Infer an approximate ISO-8601 date from a CC-MAIN-YYYY-WW config name."""
    m = re.match(r"CC-MAIN-(\d{4})-(\d{2})", config_name)
    if m:
        year = int(m.group(1))
        week = int(m.group(2))
        # ISO week to approximate Monday date
        from datetime import date
        try:
            return date.fromisocalendar(year, min(max(week, 1), 52), 1).isoformat()
        except ValueError:
            return f"{year:04d}-01-01"
    return "unknown"


def build_corpus_from_documents(
    documents: Iterable[str | tuple[str, str]],
    output_base_dir: Path,
    *,
    dataset: str,
    dataset_config: str,
    dataset_revision: str,
    snapshot_date: str,
    scoring_spec: AnyScoringSpec | None = None,
    contamination_note: str = DEFAULT_CONTAMINATION_NOTE,
    target_non_ws_chars: int | None = None,
) -> tuple[CorpusCommitment, Path]:
    """Canonicalize documents, build BLAKE3 Merkle commitment, and save offline snapshot.

    Each item in `documents` may be either a plain `str` (domain defaults to None,
    v0.1 format) or a `(text, domain)` tuple (v0.2 multi-domain / canary support).
    """
    spec = scoring_spec or ScoringSpec()
    canonical_docs: list[tuple[str, str | None]] = []
    doc_digests: list[bytes] = []
    total_bytes = 0
    total_non_ws = 0

    for item in documents:
        if isinstance(item, tuple):
            raw, domain = item
        else:
            raw, domain = item, None
        doc = canonicalize_document(raw)
        if not doc:
            continue
        doc_bytes = doc.encode("utf-8")
        canonical_docs.append((doc, domain))
        doc_digests.append(blake3_bytes(doc_bytes))
        total_bytes += len(doc_bytes)
        total_non_ws += count_non_whitespace_chars(doc)
        if target_non_ws_chars is not None and total_non_ws >= target_non_ws_chars:
            break

    if not canonical_docs:
        raise ValueError("Cannot build corpus commitment from zero non-empty documents")

    tree = MerkleTree(doc_digests)
    commitment = CorpusCommitment(
        snapshot_date=snapshot_date,
        dataset=dataset,
        dataset_config=dataset_config,
        dataset_revision=dataset_revision,
        document_count=len(canonical_docs),
        byte_count=total_bytes,
        merkle_root=tree.root_hex,
        scoring_spec_hash=spec.spec_hash(),
        contamination_note=contamination_note,
    )

    out_dir = output_base_dir / tree.root_hex[:16]
    out_dir.mkdir(parents=True, exist_ok=True)

    docs_path = out_dir / "documents.jsonl"
    with docs_path.open("w", encoding="utf-8") as f:
        for idx, (doc, domain) in enumerate(canonical_docs):
            row: dict[str, Any] = {"id": idx, "text": doc}
            if domain is not None:
                row["domain"] = domain
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(commitment.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return commitment, out_dir


def generate_synthetic_canaries(
    seed_hex: str,
    *,
    count: int = 8,
    tokens_per_canary: int = 48,
) -> list[tuple[str, str]]:
    """Deterministically generate high-entropy synthetic canary documents for contamination auditing.

    An uncontaminated model cannot predict fresh cryptographic hex-word sequences
    significantly below ~3.0 bits/byte. If a future model achieves suspiciously low
    BPB on `domain == "canary"`, corpus leakage is immediately flagged in the receipt.
    """
    import hashlib

    canaries: list[tuple[str, str]] = []
    seed_bytes = bytes.fromhex(seed_hex)
    for i in range(count):
        xof = hashlib.shake_256(seed_bytes + f":vpp-canary-v0.2:{i}".encode("utf-8"))
        raw_bytes = xof.digest(tokens_per_canary * 4)
        chunks = [raw_bytes[j : j + 4].hex() for j in range(0, len(raw_bytes), 4)]
        text = (
            f"VPP-CANARY-V02-{i:03d} "
            + " ".join(chunks)
            + f" END-CANARY-{i:03d}"
        )
        canaries.append((text, "canary"))
    return canaries


def resolve_newest_fineweb_config(dataset: str = DEFAULT_DATASET) -> str:
    """Query HF hub for the newest CC-MAIN-* config on FineWeb."""
    from datasets import get_dataset_config_names

    configs = get_dataset_config_names(dataset)
    cc_configs = sorted(c for c in configs if c.startswith("CC-MAIN-"))
    if not cc_configs:
        raise RuntimeError(f"No CC-MAIN-* configs found for {dataset}")
    return cc_configs[-1]


def build_hf_corpus_snapshot(
    output_base_dir: Path,
    *,
    dataset: str = DEFAULT_DATASET,
    dataset_config: str | None = None,
    split: str = DEFAULT_SPLIT,
    target_non_ws_chars: int = DEFAULT_TARGET_NON_WS_CHARS,
    scoring_spec: ScoringSpec | ScoringSpecV02 | None = None,
    num_canaries: int = 0,
) -> tuple[CorpusCommitment, Path]:
    """Stream a post-cutoff snapshot from HuggingFace Hub and commit it locally."""
    from datasets import load_dataset
    from huggingface_hub import HfApi

    config = dataset_config or resolve_newest_fineweb_config(dataset)
    info = HfApi().dataset_info(dataset)
    revision = info.sha or "unknown"
    snapshot_date = _infer_crawl_date(config)

    ds = load_dataset(dataset, name=config, split=split, streaming=True, revision=revision)

    def _doc_iter() -> Iterable[tuple[str, str]]:
        # First plant deterministic high-entropy synthetic canaries if requested
        if num_canaries > 0:
            from blake3 import blake3 as _blake3

            seed_hex = _blake3(
                f"{dataset}:{config}:{revision}:{snapshot_date}".encode("utf-8")
            ).hexdigest()
            for c_text, c_domain in generate_synthetic_canaries(seed_hex, count=num_canaries):
                yield (c_text, c_domain)
        for row in ds:
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                yield (text, "web")

    return build_corpus_from_documents(
        _doc_iter(),
        output_base_dir,
        dataset=dataset,
        dataset_config=config,
        dataset_revision=revision,
        snapshot_date=snapshot_date,
        scoring_spec=scoring_spec,
        target_non_ws_chars=target_non_ws_chars,
    )


def load_corpus_snapshot_with_domains(
    snapshot_dir: Path,
) -> tuple[CorpusCommitment, list[tuple[str, str]]]:
    """Load an offline corpus snapshot with optional per-document domain tags and verify Merkle root."""
    manifest_path = snapshot_dir / "manifest.json"
    docs_path = snapshot_dir / "documents.jsonl"
    commitment = CorpusCommitment.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))

    docs: list[tuple[str, str]] = []
    doc_digests: list[bytes] = []
    total_bytes = 0
    with docs_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row["text"]
            domain = str(row.get("domain", "web"))
            docs.append((text, domain))
            b = text.encode("utf-8")
            doc_digests.append(blake3_bytes(b))
            total_bytes += len(b)

    tree = MerkleTree(doc_digests)
    if tree.root_hex != commitment.merkle_root:
        raise ValueError(
            f"Corpus Merkle root mismatch: manifest={commitment.merkle_root}, computed={tree.root_hex}"
        )
    if len(docs) != commitment.document_count or total_bytes != commitment.byte_count:
        raise ValueError("Corpus document_count or byte_count mismatch against manifest")

    return commitment, docs


def load_corpus_snapshot(snapshot_dir: Path) -> tuple[CorpusCommitment, list[str]]:
    """Load an offline corpus snapshot and verify its Merkle root."""
    commitment, docs_with_domains = load_corpus_snapshot_with_domains(snapshot_dir)
    return commitment, [text for text, _ in docs_with_domains]
