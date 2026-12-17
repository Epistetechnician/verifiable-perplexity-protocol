"""VPP (Verifiable Perplexity Protocol) reference implementation."""

from .multi_metric import (
    MULTI_METRIC_SCHEMA,
    MonitorabilityAxis,
    PQCustodyFloorAxis,
    PretrainingLossAxis,
    RLCapabilityAxis,
    VppMultiMetricReceipt,
    audit_multi_metric_receipt,
    build_multi_metric_receipt,
    verify_multi_metric_receipt,
)

__version__ = "2.0.0"

__all__ = [
    "MULTI_METRIC_SCHEMA",
    "MonitorabilityAxis",
    "PQCustodyFloorAxis",
    "PretrainingLossAxis",
    "RLCapabilityAxis",
    "VppMultiMetricReceipt",
    "__version__",
    "audit_multi_metric_receipt",
    "build_multi_metric_receipt",
    "verify_multi_metric_receipt",
]
