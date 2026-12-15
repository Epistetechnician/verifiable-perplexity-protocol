"""Unit tests for canonical JSON, ScoringSpec, and fixed-point NLL math."""

import math

import pytest
import torch

from vpp.canon import canonical_digest, canonical_json_bytes
from vpp.scoring import (
    LN2,
    MICRO_SCALE,
    ScoringSpec,
    aggregate_metrics,
    compute_window_nlls_micro_nats,
    split_document_windows,
)


def test_canonical_json_determinism_and_no_floats():
    a = {"b": 1, "a": {"d": [3, 2, 1], "c": "hello"}}
    b = {"a": {"c": "hello", "d": [3, 2, 1]}, "b": 1}
    assert canonical_json_bytes(a) == canonical_json_bytes(b)
    assert canonical_digest(a) == canonical_digest(b)
    assert b" " not in canonical_json_bytes(a)

    with pytest.raises(TypeError, match="Floats are forbidden"):
        canonical_json_bytes({"x": 1.5})


def test_scoring_spec_hash_stability():
    s1 = ScoringSpec()
    s2 = ScoringSpec.from_dict(s1.to_dict())
    assert s1.spec_hash() == s2.spec_hash()
    assert len(s1.spec_hash()) == 64


def test_split_document_windows():
    spec = ScoringSpec(context_len=100, stride=100, min_window_tokens=64)
    # 250 tokens -> [0:100], [100:200], trailing 50 dropped (< 64)
    wins = split_document_windows(list(range(250)), spec)
    assert [len(w) for w in wins] == [100, 100]

    # 270 tokens -> [0:100], [100:200], [200:270] kept (>= 64)
    wins2 = split_document_windows(list(range(270)), spec)
    assert [len(w) for w in wins2] == [100, 100, 70]


def test_compute_window_nlls_uniform_logits():
    # Uniform logits over V=8 -> exact NLL at every position is ln(8)
    vocab = 8
    seq_len = 5
    logits = torch.zeros((seq_len, vocab), dtype=torch.bfloat16)
    input_ids = torch.tensor([0, 3, 7, 1, 2], dtype=torch.long)

    nlls = compute_window_nlls_micro_nats(logits, input_ids)
    assert len(nlls) == seq_len - 1
    expected_micro = int(round(math.log(vocab) * MICRO_SCALE))
    for v in nlls:
        assert abs(v - expected_micro) <= 1


def test_aggregate_metrics_bits_per_byte():
    # Suppose 100 positions, 400 UTF-8 bytes, total NLL = 400 * ln(2) nats => exactly 1.0 bits/byte
    total_nll_micro = int(round(400 * LN2 * MICRO_SCALE))
    m = aggregate_metrics(total_nll_micro, total_positions=100, total_utf8_bytes=400)
    assert abs(m.bits_per_byte_micro - 1_000_000) <= 1
    assert abs(m.mean_nll_per_token_micro_nats - int(round(4 * LN2 * MICRO_SCALE))) <= 1
