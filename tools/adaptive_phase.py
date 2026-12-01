"""Small, auditable candidate phase detector for offline BreathRing replay.

This module is deliberately independent of the firmware.  It is a candidate
to compare on recorded data, not a validated replacement or upload artifact.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class AdaptiveConfig:
    baseline_tau_s: float = 30.0
    filter_tau_s: float = 0.10
    slope_window_s: float = 0.8
    # A five-second half-cycle traverses roughly 0.2 normalized spans/second.
    # Use that nominal rate as the provisional entry point, far below the
    # previous 1.8/s (a physiologically implausible 0.56 s traverse).
    enter_slope_per_s: float = 0.25
    exit_slope_per_s: float = 0.0875
    hold_slope_per_s: float = 0.10
    active_confirm_s: float = 0.10
    opposite_confirm_s: float = 0.25
    strong_opposite_multiplier: float = 1.8
    hold_confirm_s: float = 0.60
    min_dwell_s: float = 0.60  # active-state minimum dwell
    min_hold_dwell_s: float = 0.60
    min_scale: float = 8.0
    raw_increase_is_inhale: bool = False


@dataclass(frozen=True)
class StablePhaseOutput:
    timestamp_s: float
    phase: str
    confidence: float
    filtered: float
    normalized_amp: float
    normalized_slope_per_s: float
    robust_span: float


def config_from_calibration(noise_sigma: float, robust_span: float,
                            sample_rate_hz: float = 10.0,
                            base: AdaptiveConfig = AdaptiveConfig()):
    """Apply per-wear scale without fitting population decision parameters.

    ``AdaptiveConfig`` contains population-level algorithm choices (window,
    thresholds and dwell times).  Calibration may seed only nuisance values
    that change with each wearing, currently the signal scale and polarity
    (polarity is applied by ``RealtimePhaseAB``).  Noise is retained in the API
    for provenance/future confidence estimation, but it must not silently tune
    the classifier on the same session later used for evaluation.
    """
    if not math.isfinite(robust_span) or robust_span <= 0:
        return base
    return replace(base, min_scale=max(base.min_scale, float(robust_span)))


def _regression_slope(points: deque[tuple[float, float]]) -> float:
    """Least-squares slope in raw-counts/second without a numpy dependency."""
    if len(points) < 3:
        return 0.0
    mean_t = sum(point[0] for point in points) / len(points)
    mean_y = sum(point[1] for point in points) / len(points)
    denominator = sum((point[0] - mean_t) ** 2 for point in points)
    if denominator <= 0:
        return 0.0
    return sum((t - mean_t) * (y - mean_y) for t, y in points) / denominator


def _quantile(values, fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = max(0.0, min(1.0, fraction)) * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


class StablePhaseDetector:
    """Incremental PC-side detector shared by replay and real-time A/B use."""

    def __init__(self, config: AdaptiveConfig = AdaptiveConfig()):
        self.config = config
        self.baseline = None
        self.filtered = None
        self.previous_t = None
        self.state = "HOLD"
        self.state_since = None
        self.candidate = None
        self.candidate_since = None
        self.window: deque[tuple[float, float]] = deque()
        self.scale_window: deque[tuple[float, float]] = deque()

    def update(self, timestamp: float, raw: float,
               filtered: float | None = None) -> StablePhaseOutput:
        timestamp, raw = float(timestamp), float(raw)
        if self.previous_t is None:
            self.previous_t = timestamp
            self.filtered = raw if filtered is None else float(filtered)
            self.baseline = self.filtered
            self.state_since = self.candidate_since = timestamp
        dt = max(1e-6, timestamp - self.previous_t)
        self.previous_t = timestamp
        if filtered is None:
            filter_alpha = 1.0 - math.exp(-dt / max(self.config.filter_tau_s, 1e-6))
            self.filtered += filter_alpha * (raw - self.filtered)
        else:
            self.filtered = float(filtered)
        baseline_alpha = 1.0 - math.exp(-dt / max(self.config.baseline_tau_s, 1e-6))
        self.baseline += baseline_alpha * (self.filtered - self.baseline)
        detrended = self.filtered - self.baseline

        self.window.append((timestamp, detrended))
        while self.window and timestamp - self.window[0][0] > self.config.slope_window_s:
            self.window.popleft()
        self.scale_window.append((timestamp, detrended))
        while self.scale_window and timestamp - self.scale_window[0][0] > 20.0:
            self.scale_window.popleft()
        scale_values = [value for _, value in self.scale_window]
        # P90-P10 is resistant to isolated coughs, serial spikes and adjustment
        # movements while retaining the typical guided-breath excursion.
        robust_span = _quantile(scale_values, 0.90) - _quantile(scale_values, 0.10)
        scale = max(self.config.min_scale, robust_span)
        slope = _regression_slope(self.window) / scale

        positive = "IN" if self.config.raw_increase_is_inhale else "EX"
        negative = "EX" if self.config.raw_increase_is_inhale else "IN"
        desired = self.state
        if slope >= self.config.enter_slope_per_s:
            desired = positive
        elif slope <= -self.config.enter_slope_per_s:
            desired = negative
        elif abs(slope) <= self.config.hold_slope_per_s:
            desired = "HOLD"
        elif self.state == positive and slope > self.config.exit_slope_per_s:
            desired = positive
        elif self.state == negative and slope < -self.config.exit_slope_per_s:
            desired = negative

        if desired == self.state:
            self.candidate = None
            self.candidate_since = timestamp
        else:
            if desired != self.candidate:
                self.candidate = desired
                self.candidate_since = timestamp
            if desired == "HOLD":
                confirmation = self.config.hold_confirm_s
            elif self.state != "HOLD" and desired != self.state:
                confirmation = (self.config.active_confirm_s
                                if abs(slope) >= (self.config.strong_opposite_multiplier
                                                  * self.config.enter_slope_per_s)
                                else self.config.opposite_confirm_s)
            else:
                confirmation = self.config.active_confirm_s
            dwell = (self.config.min_hold_dwell_s if self.state == "HOLD"
                     else self.config.min_dwell_s)
            if (timestamp - self.candidate_since >= confirmation
                    and timestamp - self.state_since >= dwell):
                self.state = desired
                self.state_since = timestamp
                self.candidate = None
                self.candidate_since = timestamp

        if self.state == "HOLD":
            confidence = 1.0 - abs(slope) / max(self.config.hold_slope_per_s, 1e-6)
        else:
            signed = slope if self.state == positive else -slope
            width = max(1e-6, self.config.enter_slope_per_s - self.config.exit_slope_per_s)
            confidence = (signed - self.config.exit_slope_per_s) / width
        confidence = max(0.0, min(1.0, confidence))
        return StablePhaseOutput(timestamp, self.state, confidence, self.filtered,
                                 detrended / scale, slope, scale)


def replay_adaptive_algorithm(samples, config: AdaptiveConfig = AdaptiveConfig()):
    """Return tuples compatible with the current-algorithm replay output."""
    detector = StablePhaseDetector(config)
    output = []
    for sample in samples:
        result = detector.update(sample[0], sample[1])
        output.append((result.timestamp_s, result.phase, result.filtered,
                       result.normalized_amp, result.normalized_slope_per_s))

    return output
