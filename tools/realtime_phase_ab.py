"""PC-side firmware/stable phase A/B adapter for game and F3 diagnostics.

This module never writes the device. Feed each parsed serial sample into
``RealtimePhaseAB.update`` and choose either firmware or stable output at the
consumer. Missing firmware fields remain ``None`` rather than being invented.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

try:
    from tools.adaptive_phase import (
        AdaptiveConfig, StablePhaseDetector, config_from_calibration,
    )
except ImportError:  # direct execution from tools/
    from adaptive_phase import AdaptiveConfig, StablePhaseDetector, config_from_calibration


VALID_PHASES = {"EX", "HOLD", "IN"}


@dataclass(frozen=True)
class PhaseABSample:
    timestamp_s: float
    raw: float
    firmware_phase: str | None
    stable_phase: str
    stable_confidence: float
    normalized_slope_per_s: float
    normalized_amp: float
    filtered: float
    robust_span: float
    available: bool
    confidence_ok: bool
    unavailable_reason: str | None

    def selected_phase(self, use_stable: bool = False) -> str | None:
        return self.stable_phase if use_stable else self.firmware_phase


class RealtimePhaseAB:
    """Incremental adapter intended for one instance per serial connection."""

    def __init__(self, config: AdaptiveConfig = AdaptiveConfig()):
        self.detector = StablePhaseDetector(config)
        self.sample_count = 0
        self.started_at_s = None

    @classmethod
    def from_calibration(cls, noise_sigma: float, robust_span: float,
                         sample_rate_hz: float = 10.0,
                         polarity: str | None = None):
        config = config_from_calibration(noise_sigma, robust_span, sample_rate_hz)
        if polarity is not None:
            if polarity not in ("raw_increase_is_exhale", "raw_increase_is_inhale"):
                raise ValueError(f"unsupported calibration polarity: {polarity}")
            config = replace(
                config,
                raw_increase_is_inhale=polarity == "raw_increase_is_inhale",
            )
        return cls(config)

    def update(self, timestamp_s: float, raw: float,
               firmware_phase: str | None = None,
               filtered: float | None = None) -> PhaseABSample:
        phase = firmware_phase.upper() if firmware_phase else None
        if phase not in VALID_PHASES:
            phase = None
        stable = self.detector.update(timestamp_s, raw, filtered)
        self.sample_count += 1
        if self.started_at_s is None:
            self.started_at_s = float(timestamp_s)
        warmup_s = float(timestamp_s) - self.started_at_s
        # Availability and confidence gating live with the signal adapter. The
        # UI consumes these booleans and defines no threshold of its own.
        available = self.sample_count >= 3 and warmup_s >= self.detector.config.slope_window_s
        confidence_ok = available and stable.confidence > 0.0
        unavailable_reason = None if available else "warming up stable phase"
        return PhaseABSample(
            timestamp_s=float(timestamp_s),
            raw=float(raw),
            firmware_phase=phase,
            stable_phase=stable.phase,
            stable_confidence=stable.confidence,
            normalized_slope_per_s=stable.normalized_slope_per_s,
            normalized_amp=stable.normalized_amp,
            filtered=stable.filtered,
            robust_span=stable.robust_span,
            available=available,
            confidence_ok=confidence_ok,
            unavailable_reason=unavailable_reason,
        )

    def update_packet(self, timestamp_s: float, packet: dict) -> PhaseABSample:
        """Consume ``marked_capture.parse_serial_packet``-style dictionaries."""
        if "raw" not in packet:
            raise ValueError("raw is required for PC stable-phase inference")
        return self.update(
            timestamp_s,
            packet["raw"],
            packet.get("predicted_phase"),
            packet.get("filtered"),
        )
