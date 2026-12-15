"""Anytime-valid e-process adjudication for VPP v0.2.

Implements sequential, optional-stopping-safe hypothesis testing via betting
supermartingales (Ramdas et al. 2023; Waudby-Smith & Ramdas 2024) specifically
adapted for **unbounded** cross-entropy negative log-likelihoods (NLLs).

Why RFC-008 v0.1's naive linear factor `1 + lambda * (mu - X_t) / c` is unsafe:
VPP forbids NLL capping, so `X_t` is unbounded above and can make the factor
negative on rare tokens, breaking supermartingale nonnegativity.

VPP v0.2 resolves this with a strictly bounded odd-monotone transform:
    z_t = tanh((d_t - hw_tolerance) / scale) in (-1, 1)
where `d_t = recomputed_nll_t - committed_nll_t` is the signed downward-bias
(positive when a prover systematically under-reports loss, e.g. by capping,
shaving, or fabricating leaves).

Under H0: E[z_t | F_{t-1}] <= 0 (honest evaluation within hardware drift
tolerance `hw_tolerance`), for any F_{t-1}-predictable bet `lambda_t in [0, 0.5]`,
    E_n = prod_{t=1}^n (1 + lambda_t * z_t)
is a strictly positive nonnegative supermartingale with E[E_n] <= 1.
By Ville's inequality, P_H0(exists n >= 1 : E_n >= 1/alpha) <= alpha.

All serialized transcript fields are fixed-point integers (no IEEE-754 floats)
for canonical JSON compatibility.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

MICRO_SCALE = 1_000_000

# Default significance level alpha = 0.001 (1000 ppm -> rejection threshold E >= 1000)
DEFAULT_ALPHA_PPM = 1_000
# Default cross-hardware bf16/fp32 drift tolerance: 0.005 nats (5,000 micro-nats)
DEFAULT_HW_TOLERANCE_MICRO_NATS = 5_000
# Scale parameter for tanh transform: 0.10 nats (100,000 micro-nats)
DEFAULT_TANH_SCALE_MICRO_NATS = 100_000
# Maximum predictable betting fraction (strictly < 1 guarantees 1 + lambda * z > 0)
MAX_BET = 0.5


@dataclass(frozen=True)
class EProcessTranscript:
    mode: str  # "spot-check-diff" or "mean-consistency"
    samples_evaluated: int
    alpha_ppm: int
    hw_tolerance_micro_nats: int
    scale_micro_nats: int
    threshold_log_e_micro: int  # round(ln(1/alpha) * 1e6)
    final_log_e_micro: int  # round(ln(E_n) * 1e6)
    max_log_e_micro: int  # round(max_{t<=n} ln(E_t) * 1e6)
    mean_diff_micro_nats: int  # mean(recomputed - committed) in micro-nats
    max_abs_diff_micro_nats: int  # max |recomputed - committed| in micro-nats
    verdict: str  # "CONSISTENT" or "FRAUD_DETECTED"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def rejected(self) -> bool:
        return self.verdict == "FRAUD_DETECTED"


class SpotCheckEProcess:
    """Anytime-valid betting e-process testing whether a prover under-reported NLLs.

    Given pairs `(committed_micro, recomputed_micro)` from beacon-challenged
    window spot-checks, tests:
      H0: prover did not systematically under-report NLL beyond `hw_tolerance_micro_nats`
      H1: prover systematically under-reported NLL (capping, shaving, forged leaves)
    """

    def __init__(
        self,
        *,
        alpha_ppm: int = DEFAULT_ALPHA_PPM,
        hw_tolerance_micro_nats: int = DEFAULT_HW_TOLERANCE_MICRO_NATS,
        scale_micro_nats: int = DEFAULT_TANH_SCALE_MICRO_NATS,
        max_bet: float = MAX_BET,
    ) -> None:
        if alpha_ppm <= 0 or alpha_ppm >= MICRO_SCALE:
            raise ValueError(f"alpha_ppm must be in (0, {MICRO_SCALE}), got {alpha_ppm}")
        if hw_tolerance_micro_nats < 0:
            raise ValueError("hw_tolerance_micro_nats must be >= 0")
        if scale_micro_nats <= 0:
            raise ValueError("scale_micro_nats must be > 0")
        if not (0.0 < max_bet < 1.0):
            raise ValueError("max_bet must be in (0, 1)")

        self.alpha_ppm = int(alpha_ppm)
        self.hw_tolerance_micro_nats = int(hw_tolerance_micro_nats)
        self.scale_micro_nats = int(scale_micro_nats)
        self.max_bet = float(max_bet)
        self.threshold_log_e = math.log(MICRO_SCALE / self.alpha_ppm)

        self._n = 0
        self._log_e = 0.0
        self._max_log_e = 0.0
        self._sum_z = 0.0
        self._sum_z2 = 0.0
        self._sum_diff = 0
        self._max_abs_diff = 0

    def _predictable_bet(self) -> float:
        """Predictable plug-in Kelly-style bet using only strictly past observations."""
        if self._n == 0:
            return 0.25 * self.max_bet
        # Shrinkage estimator of E[z] / E[z^2], clamped to [0, max_bet]
        prior_n = 4.0
        est_mean = self._sum_z / (self._n + prior_n)
        est_second = (self._sum_z2 + 0.25 * prior_n) / (self._n + prior_n)
        if est_mean <= 0.0:
            return 0.0
        raw = est_mean / max(est_second, 1e-6)
        return min(self.max_bet, max(0.0, raw))

    def update(self, committed_micro_nats: int, recomputed_micro_nats: int) -> float:
        """Consume one `(committed, recomputed)` pair and return current `ln(E_n)`.

        Uses a symmetric dead-zone odd-monotone transform `z_t in (-1, 1)`:
          - `|diff| <= hw_tolerance` -> `z_t = 0` (no false drag from exact matches / tiny GPU jitter)
          - `diff > +hw_tolerance`   -> `z_t = +tanh((diff - hw_tolerance) / scale)`
          - `diff < -hw_tolerance`   -> `z_t = -tanh((-diff - hw_tolerance) / scale)`
        Under H0 (symmetric zero-mean hardware drift), E[z_t | F_{t-1}] = 0 <= 0,
        preserving the exact supermartingale property and Ville's inequality while
        giving high power against sparse tail-capping attacks.
        """
        diff = int(recomputed_micro_nats) - int(committed_micro_nats)
        if diff > self.hw_tolerance_micro_nats:
            z = math.tanh((diff - self.hw_tolerance_micro_nats) / self.scale_micro_nats)
        elif diff < -self.hw_tolerance_micro_nats:
            z = -math.tanh((-diff - self.hw_tolerance_micro_nats) / self.scale_micro_nats)
        else:
            z = 0.0

        lam = self._predictable_bet()
        factor = 1.0 + lam * z
        # Guaranteed > 0 because lam in [0, max_bet < 1] and z in (-1, 1)
        self._log_e += math.log(factor)
        if self._log_e > self._max_log_e:
            self._max_log_e = self._log_e

        self._n += 1
        self._sum_z += z
        self._sum_z2 += z * z
        self._sum_diff += diff
        abs_diff = abs(diff)
        if abs_diff > self._max_abs_diff:
            self._max_abs_diff = abs_diff

        return self._log_e

    def update_batch(self, pairs: Sequence[tuple[int, int]]) -> EProcessTranscript:
        for committed, recomputed in pairs:
            self.update(committed, recomputed)
        return self.transcript()

    def transcript(self) -> EProcessTranscript:
        mean_diff = int(round(self._sum_diff / self._n)) if self._n > 0 else 0
        verdict = "FRAUD_DETECTED" if self._max_log_e >= self.threshold_log_e else "CONSISTENT"
        return EProcessTranscript(
            mode="spot-check-diff",
            samples_evaluated=self._n,
            alpha_ppm=self.alpha_ppm,
            hw_tolerance_micro_nats=self.hw_tolerance_micro_nats,
            scale_micro_nats=self.scale_micro_nats,
            threshold_log_e_micro=int(round(self.threshold_log_e * MICRO_SCALE)),
            final_log_e_micro=int(round(self._log_e * MICRO_SCALE)),
            max_log_e_micro=int(round(self._max_log_e * MICRO_SCALE)),
            mean_diff_micro_nats=mean_diff,
            max_abs_diff_micro_nats=self._max_abs_diff,
            verdict=verdict,
        )


def adjudicate_spot_check(
    pairs: Sequence[tuple[int, int]],
    *,
    alpha_ppm: int = DEFAULT_ALPHA_PPM,
    hw_tolerance_micro_nats: int = DEFAULT_HW_TOLERANCE_MICRO_NATS,
    scale_micro_nats: int = DEFAULT_TANH_SCALE_MICRO_NATS,
) -> EProcessTranscript:
    """Convenience wrapper to run `SpotCheckEProcess` over a sequence of pairs."""
    ep = SpotCheckEProcess(
        alpha_ppm=alpha_ppm,
        hw_tolerance_micro_nats=hw_tolerance_micro_nats,
        scale_micro_nats=scale_micro_nats,
    )
    return ep.update_batch(pairs)


def adjudicate_claimed_mean(
    claimed_mean_micro_nats: int,
    observed_nlls_micro_nats: Sequence[int],
    *,
    alpha_ppm: int = DEFAULT_ALPHA_PPM,
    tolerance_micro_nats: int = DEFAULT_HW_TOLERANCE_MICRO_NATS,
    scale_micro_nats: int = 1_000_000,
) -> EProcessTranscript:
    """Anytime-valid test of a claimed mean NLL against sequentially sampled honest NLLs.

    Useful in T0/T2 settings where the prover claims an aggregate mean without
    exposing a Merkle Sum Tree. Tests H0: true mean <= claimed_mean + tolerance.
    """
    ep = SpotCheckEProcess(
        alpha_ppm=alpha_ppm,
        hw_tolerance_micro_nats=tolerance_micro_nats,
        scale_micro_nats=scale_micro_nats,
    )
    for obs in observed_nlls_micro_nats:
        ep.update(claimed_mean_micro_nats, obs)
    tr = ep.transcript()
    return EProcessTranscript(
        mode="mean-consistency",
        samples_evaluated=tr.samples_evaluated,
        alpha_ppm=tr.alpha_ppm,
        hw_tolerance_micro_nats=tr.hw_tolerance_micro_nats,
        scale_micro_nats=tr.scale_micro_nats,
        threshold_log_e_micro=tr.threshold_log_e_micro,
        final_log_e_micro=tr.final_log_e_micro,
        max_log_e_micro=tr.max_log_e_micro,
        mean_diff_micro_nats=tr.mean_diff_micro_nats,
        max_abs_diff_micro_nats=tr.max_abs_diff_micro_nats,
        verdict=tr.verdict,
    )
