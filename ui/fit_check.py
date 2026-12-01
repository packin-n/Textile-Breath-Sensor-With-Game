"""UI-only policy for turning calibration output into a short Fit Check.

Signal thresholds and classifications remain owned by the existing calibration
controller.  This module only decides whether its result blocks play, warns,
or permits a non-scored research/observation session.
"""

from dataclasses import dataclass
import math


FIT_CHECK_MIN_S = 15.0
FIT_CHECK_MAX_S = 40.0  # 8 s rest + 8 x 3 s guided + >= 6 s free breathing (+2 s margin)

HARD_BLOCK_REASONS = frozenset({
    "serial_disconnected",
    "excessive_packet_loss",
    "excessive_missing_raw",
    "sustained_adc_saturation",
    "range_below_hard_minimum",
})


@dataclass(frozen=True)
class FitCheckDecision:
    state: str  # CHECKING, PASS, SOFT_WARNING, HARD_BLOCK
    can_continue_scored: bool
    can_continue_observation: bool
    hard_reasons: tuple[str, ...]
    warning_reasons: tuple[str, ...]
    confidence_label: str


def assess_fit_check(snapshot, runtime_mode="LIVE", hard_min_span=None):
    """Map a controller snapshot to UI flow without changing signal results."""

    if snapshot is None:
        return FitCheckDecision("CHECKING", False, False, (), (), "PENDING")

    reasons = tuple(dict.fromkeys(snapshot.reasons))
    hard = [reason for reason in reasons if reason in HARD_BLOCK_REASONS]
    if runtime_mode in ("SERIAL_DISCONNECTED", "SERIAL_ERROR") and "serial_disconnected" not in hard:
        hard.append("serial_disconnected")

    robust_span = snapshot.quality_metrics.get("robust_span")
    if hard_min_span is not None:
        try:
            no_dynamic_range = math.isfinite(float(robust_span)) and float(robust_span) < float(hard_min_span)
        except (TypeError, ValueError):
            no_dynamic_range = False
        if no_dynamic_range and "range_below_hard_minimum" not in hard:
            hard.append("range_below_hard_minimum")

    warnings = tuple(reason for reason in reasons if reason not in hard)
    if hard:
        return FitCheckDecision(
            "HARD_BLOCK", False, False, tuple(hard), warnings, "UNUSABLE"
        )
    if snapshot.can_start and not warnings:
        return FitCheckDecision("PASS", True, False, (), warnings, "CALIBRATED")
    if ((snapshot.can_start and warnings)
            or snapshot.elapsed_s >= FIT_CHECK_MAX_S
            or snapshot.status == "FAIL_REWEAR"):
        return FitCheckDecision(
            "SOFT_WARNING", False, True, (), warnings or ("calibration_not_confirmed",),
            "LOW / UNVERIFIED",
        )
    return FitCheckDecision("CHECKING", False, False, (), warnings, "PENDING")
