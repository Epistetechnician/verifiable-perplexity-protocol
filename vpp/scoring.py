"""VPP v0.1 ScoringSpec definition and fixed-point NLL math.

All per-position NLLs are computed in float32 from upcast logits and quantized
to fixed-point integer micro-nats (scale 1e6). Global aggregation sums integer
micro-nats directly, eliminating floating-point accumulation drift.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .canon import canonical_digest

MICRO_SCALE = 1_000_000
LN2 = math.log(2.0)


@dataclass(frozen=True)
class ScoringSpec:
    spec_version: str = "vpp-0.1"
    context_len: int = 2048
    stride: int = 2048
    min_window_tokens: int = 64
    nll_unit: str = "micro-nats"
    aggregation: str = "global-sums"
    capping: str = "none"
    document_boundary: str = "independent"
    first_positions: str = "all-scored"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def spec_hash(self) -> str:
        return canonical_digest(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScoringSpec":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class ScoringSpecV02:
    """VPP v0.2 ScoringSpec: pinned dtype, tokenizer-independent byte filtering, Merkle Sum Tree."""

    spec_version: str = "vpp-0.2"
    context_len: int = 2048
    stride: int = 2048
    min_doc_bytes: int = 256
    min_window_tokens: int = 2
    dtype: str = "bfloat16"
    byte_accounting: str = "corpus-utf8-no-special"
    commitment_tree: str = "merkle-sum-tree-blake3"
    nll_unit: str = "micro-nats"
    aggregation: str = "global-sums"
    capping: str = "none"
    document_boundary: str = "independent"
    first_positions: str = "all-scored"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def spec_hash(self) -> str:
        return canonical_digest(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScoringSpecV02":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


AnyScoringSpec = ScoringSpec | ScoringSpecV02


def parse_scoring_spec(d: dict[str, Any]) -> AnyScoringSpec:
    if d.get("spec_version") == "vpp-0.2":
        return ScoringSpecV02.from_dict(d)
    return ScoringSpec.from_dict(d)


def document_passes_filter(text: str, spec: AnyScoringSpec) -> bool:
    """In v0.2, filter documents by canonical UTF-8 byte length (tokenizer-independent)."""
    if isinstance(spec, ScoringSpecV02):
        return len(text.encode("utf-8")) >= spec.min_doc_bytes
    return True


def nll_to_micro_nats(nll_nats: float) -> int:
    """Quantize a non-negative NLL in nats to fixed-point integer micro-nats."""
    if not math.isfinite(nll_nats):
        raise ValueError(f"Non-finite NLL encountered: {nll_nats}")
    return max(0, int(round(nll_nats * MICRO_SCALE)))


def split_document_windows(
    token_ids: Sequence[int],
    spec: ScoringSpec,
) -> list[list[int]]:
    """Split a single document's token IDs into non-overlapping windows per ScoringSpec.

    Windows shorter than `spec.min_window_tokens` are dropped.
    Documents are never concatenated across boundaries.
    """
    n = len(token_ids)
    windows: list[list[int]] = []
    start = 0
    while start < n:
        end = min(start + spec.context_len, n)
        if end - start >= spec.min_window_tokens:
            windows.append(list(token_ids[start:end]))
        start += spec.stride
    return windows


def compute_window_nlls_micro_nats(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> list[int]:
    """Compute per-position NLL in integer micro-nats for a single window.

    Args:
        logits: Tensor of shape (seq_len, vocab_size) in any float dtype.
        input_ids: Tensor of shape (seq_len,) of integer token IDs.

    Returns:
        List of `seq_len - 1` integer micro-nat NLLs where entry `t` is
        `-ln p(input_ids[t+1] | input_ids[:t+1])`.
    """
    if logits.ndim != 2 or input_ids.ndim != 1:
        raise ValueError(
            f"Expected logits (L, V) and input_ids (L,), got {tuple(logits.shape)} and {tuple(input_ids.shape)}"
        )
    if logits.shape[0] != input_ids.shape[0]:
        raise ValueError("logits and input_ids sequence lengths must match")
    if logits.shape[0] < 2:
        return []

    shift_logits = logits[:-1].to(torch.float32)
    shift_targets = input_ids[1:].to(torch.long)
    losses = F.cross_entropy(shift_logits, shift_targets, reduction="none")
    # Convert on CPU in float64 to avoid precision loss when multiplying by 1e6
    losses_list = losses.detach().cpu().to(torch.float64).tolist()
    return [nll_to_micro_nats(v) for v in losses_list]


def compute_window_scored_utf8_bytes(
    tokenizer: Any,
    window_token_ids: Sequence[int],
    *,
    skip_special_tokens: bool = False,
) -> int:
    """Count UTF-8 bytes of the scored target tokens `window_token_ids[1:]`.

    In v0.1 (`skip_special_tokens=False`), special token literal strings could
    be included if present. In v0.2 (`skip_special_tokens=True`), special tokens
    are excluded so they can never inflate the byte denominator.
    """
    if len(window_token_ids) < 2:
        return 0
    decoded = tokenizer.decode(list(window_token_ids[1:]), skip_special_tokens=skip_special_tokens)
    return len(decoded.encode("utf-8"))


def verify_aggregate_math(
    total_nll_micro_nats: int,
    total_positions: int,
    total_utf8_bytes: int,
    mean_nll_per_token_micro_nats: int,
    bits_per_byte_micro: int,
) -> tuple[bool, str]:
    """Verify that reported fixed-point aggregate metrics match integer sums."""
    if total_positions <= 0 or total_utf8_bytes <= 0 or total_nll_micro_nats < 0:
        return False, "Non-positive counts or negative total_nll_micro_nats"
    expected = aggregate_metrics(total_nll_micro_nats, total_positions, total_utf8_bytes)
    if expected.mean_nll_per_token_micro_nats != mean_nll_per_token_micro_nats:
        return (
            False,
            f"mean_nll_per_token_micro_nats mismatch: claimed={mean_nll_per_token_micro_nats}, "
            f"expected={expected.mean_nll_per_token_micro_nats}",
        )
    if expected.bits_per_byte_micro != bits_per_byte_micro:
        return (
            False,
            f"bits_per_byte_micro mismatch: claimed={bits_per_byte_micro}, "
            f"expected={expected.bits_per_byte_micro}",
        )
    return True, "ok"


@dataclass(frozen=True)
class AggregateMetrics:
    total_positions: int
    total_utf8_bytes: int
    total_nll_micro_nats: int
    mean_nll_per_token_micro_nats: int
    bits_per_byte_micro: int

    @property
    def mean_nll_per_token_nats(self) -> float:
        return self.mean_nll_per_token_micro_nats / MICRO_SCALE

    @property
    def bits_per_byte(self) -> float:
        return self.bits_per_byte_micro / MICRO_SCALE


def aggregate_metrics(
    total_nll_micro_nats: int,
    total_positions: int,
    total_utf8_bytes: int,
) -> AggregateMetrics:
    """Compute global fixed-point aggregate metrics from global integer sums."""
    if total_positions <= 0:
        raise ValueError("total_positions must be > 0")
    if total_utf8_bytes <= 0:
        raise ValueError("total_utf8_bytes must be > 0")

    mean_nll_per_token_micro = int(round(total_nll_micro_nats / total_positions))
    nats_per_byte = (total_nll_micro_nats / MICRO_SCALE) / total_utf8_bytes
    bits_per_byte = nats_per_byte / LN2
    bits_per_byte_micro = int(round(bits_per_byte * MICRO_SCALE))

    return AggregateMetrics(
        total_positions=total_positions,
        total_utf8_bytes=total_utf8_bytes,
        total_nll_micro_nats=total_nll_micro_nats,
        mean_nll_per_token_micro_nats=mean_nll_per_token_micro,
        bits_per_byte_micro=bits_per_byte_micro,
    )
