"""What BinSnap learns from one kitchen, and when it asks for the scale.

A kitchen's memory is the list of photos staff also put on a scale. From it we get:

- a **correction**: ridge regression of this kitchen's log residuals on the 64-d
  photo coordinates. With a handful of readings it is essentially a shrunk bias
  shift (fixes "this phone is always held closer"); with dozens it starts to
  learn this kitchen's own dishes.
- an **interval** that widens if this kitchen's recent errors are worse than the
  public-data ones.
- a **decision**: accept the photo estimate or ask for the scale.

The decision is deliberately simple and explainable. Per-photo confidence signals
are weak on this data (see eval/RESULTS.md, risk-coverage), while a systematic bias
(phone held closer, a different tray) is what really corrupts a ledger and is cheap
to detect. So most of the safety comes from kitchen-level rules: weigh the first
few, keep spot-checking, and go back to the scale while recent checks show a bias.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .head import Estimate, MassHead

# policy constants (chosen before the cafe2 evaluation, not tuned on it)
WARMUP_READINGS = 5        # always weigh until the kitchen has this many scale readings
SPOT_CHECK_EVERY = 5       # after warm-up, weigh every 5th snap
DRIFT_WINDOW = 10          # look at the last 10 scale readings ...
DRIFT_BIAS = 0.20          # ... and weigh everything while they are off by more than ~20% on average, in one direction
CORR_INTERCEPT_LAMBDA = 2.0
CORR_SLOPE_LAMBDA = 30.0
LEVEL = 0.9

REASON_TEXT = {
    "calibrating": "Still learning this kitchen: please put this one on the scale.",
    "novel": "This photo doesn't look like anything I've been checked on. Please weigh it.",
    "uncertain": "I can't narrow this one down from the photo. Please weigh it.",
    "drift": "My recent estimates here have been off. Please weigh it so I can re-calibrate.",
    "spot_check": "Routine spot check: please weigh this one so I stay honest.",
    "ok": "Photo estimate accepted.",
}


@dataclass
class Reading:
    z: np.ndarray            # photo coordinates
    log_pred: float          # global model's log-gram prediction
    log_true: float          # scale
    log_shown: float | None = None  # what the app showed at the time (for drift tracking)
    difficulty: float = 1.0


@dataclass
class Decision:
    action: str              # "accept" | "weigh"
    reason: str
    grams: float
    lo: float
    hi: float
    message: str = ""

    def __post_init__(self):
        self.message = REASON_TEXT[self.reason]


@dataclass
class Kitchen:
    head: MassHead
    readings: list[Reading] = field(default_factory=list)
    snaps_since_check: int = 0

    # ---- learning ----
    def add_reading(self, est: Estimate, true_grams: float, shown_grams: float | None = None) -> None:
        shown = np.log(shown_grams) if shown_grams else None
        self.readings.append(Reading(est.z, est.log_grams, float(np.log(true_grams)), shown, est.difficulty))
        self.snaps_since_check = 0

    def _coef(self) -> np.ndarray | None:
        k = len(self.readings)
        if k == 0:
            return None
        F = np.hstack([np.ones((k, 1)), np.array([r.z for r in self.readings])])
        r = np.array([x.log_true - x.log_pred for x in self.readings])
        R = np.eye(F.shape[1]) * CORR_SLOPE_LAMBDA
        R[0, 0] = CORR_INTERCEPT_LAMBDA
        return np.linalg.solve(F.T @ F + R, F.T @ r)

    def correction(self, z: np.ndarray) -> float:
        c = self._coef()
        return 0.0 if c is None else float(c[0] + z @ c[1:])

    def recent_bias(self) -> float | None:
        """Mean signed log error (shown - true) over the last scale readings; None if too few."""
        e = [r.log_shown - r.log_true for r in self.readings[-DRIFT_WINDOW:] if r.log_shown is not None]
        return float(np.mean(e)) if len(e) >= 5 else None

    def interval_q(self) -> float:
        """Conformal quantile; widened when this kitchen's own scores are worse than the public-data ones."""
        q = self.head.q[LEVEL]
        own = [abs(r.log_shown - r.log_true) / r.difficulty for r in self.readings if r.log_shown is not None]
        if len(own) >= 10:
            q = max(q, float(np.quantile(own, LEVEL)))
        return q

    # ---- deciding ----
    def predict(self, est: Estimate) -> tuple[float, float, float]:
        lp = est.log_grams + self.correction(est.z)
        half = self.interval_q() * est.difficulty
        return float(np.exp(lp)), float(np.exp(lp - half)), float(np.exp(lp + half))

    def decide(self, est: Estimate, count: bool = True) -> Decision:
        grams, lo, hi = self.predict(est)
        if len(self.readings) < WARMUP_READINGS:
            reason = "calibrating"
        elif est.novelty > self.head.novelty_tau:
            reason = "novel"
        elif est.difficulty > self.head.diff_tau:
            reason = "uncertain"
        elif (bias := self.recent_bias()) is not None and abs(bias) > DRIFT_BIAS:
            reason = "drift"
        elif self.snaps_since_check + 1 >= SPOT_CHECK_EVERY:
            reason = "spot_check"
        else:
            reason = "ok"
        if count and reason == "ok":
            self.snaps_since_check += 1
        return Decision("accept" if reason == "ok" else "weigh", reason, grams, lo, hi)

    def kitchen_ref(self) -> np.ndarray:
        return np.array([r.z for r in self.readings]) if self.readings else np.zeros((0, 0))

