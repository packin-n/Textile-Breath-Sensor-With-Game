"""Adaptive-duration BreathRing calibration API for UI and offline tools.

The API learns signal polarity and scale; it never treats the prompted pace as
the participant's natural BPM.  It is offline/UI support only and does not write
firmware parameters or upload a device.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import math

import numpy as np

try:
    from tools import replay_evaluate, session_quality
    from tools.adaptive_phase import config_from_calibration
except ImportError:  # direct execution from tools/
    import replay_evaluate
    import session_quality
    from adaptive_phase import config_from_calibration


@dataclass(frozen=True)
class CalibrationLimits:
    absolute_min_s: float = 38.0  # rest 8 s + 8 x 3 s guided + 6 s free breathing: never decide before it is complete
    recommended_min_s: float = 60.0
    recommended_max_s: float = 90.0
    absolute_max_s: float = 180.0
    min_wear_rest_s: float = 8.0
    min_guided_phases: int = 4
    min_validation_s: float = 6.0
    min_span: float = 12.0
    hard_min_span: float = 6.0
    min_snr: float = 5.0
    early_snr: float = 8.0
    min_polarity_confidence: float = 0.875
    early_polarity_confidence: float = 1.0
    max_drift_ratio: float = 0.50
    early_max_drift_ratio: float = 0.25
    max_missing_fraction: float = 0.02
    hard_missing_fraction: float = 0.05
    max_saturation_run_s: float = 1.0
    hard_artifact_fraction: float = 0.20
    population_scale: float = 20.0
    population_noise_sigma: float = 1.0
    population_polarity: str = "raw_increase_is_exhale"


@dataclass(frozen=True)
class CalibrationResult:
    status: str  # COLLECTING, PASS_EARLY, PASS, EXTEND, FAIL_REWEAR
    can_start: bool
    duration_s: float
    suggested_total_s: float
    reasons: tuple[str, ...]
    metrics: dict
    learned: dict

    def to_dict(self):
        result = asdict(self)
        result["reasons"] = list(self.reasons)
        return result


def _event_time(events, name):
    return next((timestamp for timestamp, event in events
                 if event.upper() == name), None)


def _robust_sigma(values):
    if len(values) < 3:
        return math.nan
    differences = np.diff(values)
    center = np.median(differences)
    return float(1.4826 * np.median(np.abs(differences - center)) / math.sqrt(2.0))


def _linear_slope(samples):
    if len(samples) < 3:
        return math.nan
    times = np.array([item[0] for item in samples], dtype=float)
    values = np.array([item[1] for item in samples], dtype=float)
    return float(np.polyfit(times - times[0], values, 1)[0])


def evaluate_calibration(records, events,
                         limits: CalibrationLimits = CalibrationLimits()):
    samples = [(record.host_s, record.raw) for record in records]
    if len(samples) < 2:
        return CalibrationResult("COLLECTING", False, 0.0,
                                 limits.recommended_min_s,
                                 ("need_samples",), {}, {})
    start, end = samples[0][0], samples[-1][0]
    duration = end - start
    rest_start = _event_time(events, "REST_START")
    # the quiet rest ends at the first guided cue, inhale or exhale
    first_exhale = next((t for t, event in events
                         if event.upper().startswith(("EXHALE_START", "INHALE_START"))), None)
    validation_start = _event_time(events, "FREE_BREATH_START")
    has_free_validation = validation_start is not None
    if validation_start is None:
        validation_start = _event_time(events, "POST_REST_START")
    session_end = _event_time(events, "END_CUE") or end

    wear_rest_s = (first_exhale - rest_start
                   if rest_start is not None and first_exhale is not None else 0.0)
    validation_s = (max(0.0, min(end, session_end) - validation_start)
                    if validation_start is not None else 0.0)
    intervals = session_quality._phase_intervals(events)
    guided = [(a, b, phase) for a, b, phase, _ in intervals
              if phase in ("EX", "IN")]

    raw_values = np.array([raw for _, raw in samples], dtype=float)
    robust_span = float(np.percentile(raw_values, 95) - np.percentile(raw_values, 5))
    rest_values = [raw for timestamp, raw in samples
                   if rest_start is not None and first_exhale is not None
                   and rest_start + 1.0 <= timestamp < first_exhale - 0.5]
    noise_sigma = _robust_sigma(rest_values)
    snr = robust_span / max(noise_sigma, 1.0) if math.isfinite(noise_sigma) else math.nan

    changes = {"EX": [], "IN": []}
    slopes = []
    for interval_start, interval_end, phase in guided:
        segment = [(t, raw) for t, raw in samples
                   if interval_start + 0.5 <= t < interval_end - 0.5]
        if len(segment) < 3:
            continue
        first_values = [raw for t, raw in segment if t < interval_start + 1.5]
        last_values = [raw for t, raw in segment if t >= interval_end - 1.5]
        if first_values and last_values:
            changes[phase].append(float(np.median(last_values) - np.median(first_values)))
        slope = _linear_slope(segment)
        if math.isfinite(slope):
            slopes.append(abs(slope))

    forward = sum(change > 0 for change in changes["EX"]) + sum(
        change < 0 for change in changes["IN"])
    reverse = sum(change < 0 for change in changes["EX"]) + sum(
        change > 0 for change in changes["IN"])
    direction_count = len(changes["EX"]) + len(changes["IN"])
    polarity_confidence = (max(forward, reverse) / direction_count
                           if direction_count else math.nan)
    polarity = ("raw_increase_is_exhale" if forward >= reverse
                else "raw_increase_is_inhale")

    validation_values = [raw for timestamp, raw in samples
                         if validation_start is not None
                         and validation_start <= timestamp <= min(end, session_end)]
    validation_span = (float(np.percentile(validation_values, 95)
                             - np.percentile(validation_values, 5))
                       if len(validation_values) >= 10 else math.nan)
    wear_median = float(np.median(rest_values)) if rest_values else math.nan
    validation_median = (float(np.median(validation_values))
                         if validation_values else math.nan)
    drift_ratio = (abs(validation_median - wear_median) / robust_span
                   if robust_span > 0 and math.isfinite(wear_median)
                   and math.isfinite(validation_median) else math.nan)

    timing = replay_evaluate.sample_timing(samples)
    device = replay_evaluate.device_timing(records)
    # Prefer the device clock: host arrival gaps also include game-loop
    # stalls that delay, but do not lose, samples.
    missing = (device["device_missing_samples"]
               if math.isfinite(device["device_missing_samples"])
               else timing["estimated_missing_samples"])
    missing_fraction = missing / (len(samples) + missing)
    saturation_run = session_quality._max_saturation_run(samples)
    raw_differences = np.abs(np.diff(raw_values))
    artifact_jump = max(8.0, 0.75 * max(robust_span, limits.hard_min_span))
    artifact_fraction = (float(np.mean(raw_differences > artifact_jump))
                         if len(raw_differences) else 0.0)

    # Normalize a quiet raw slope into the same span/second units used by the
    # state machine. This is a safe starting range, not a fitted classifier.
    quiet_pairs = [(t, raw) for t, raw in samples
                   if rest_start is not None and first_exhale is not None
                   and rest_start + 1.0 <= t < first_exhale - 0.5]
    quiet_slopes = []
    for index in range(len(quiet_pairs)):
        right_t = quiet_pairs[index][0]
        window = [item for item in quiet_pairs
                  if right_t - 0.9 <= item[0] <= right_t]
        slope = _linear_slope(window)
        if math.isfinite(slope):
            quiet_slopes.append(abs(slope) / max(robust_span, limits.min_span))
    quiet_slope_p95 = (float(np.percentile(quiet_slopes, 95))
                       if quiet_slopes else math.nan)
    guided_normalized_slope = ((float(np.median(slopes)) / max(robust_span, limits.min_span))
                               if slopes else math.nan)
    slope_separation = (guided_normalized_slope / max(quiet_slope_p95, 0.01)
                        if math.isfinite(guided_normalized_slope)
                        and math.isfinite(quiet_slope_p95) else math.nan)
    sample_rate = replay_evaluate.sample_timing(samples)["rate_hz"]
    detector_config = config_from_calibration(noise_sigma, robust_span, sample_rate)

    metrics = {
        "wear_rest_s": wear_rest_s,
        "guided_phase_count": direction_count,
        "validation_s": validation_s,
        "has_free_validation": has_free_validation,
        "robust_span": robust_span,
        "noise_sigma": noise_sigma,
        "snr": snr,
        "polarity_confidence": polarity_confidence,
        "drift_ratio": drift_ratio,
        "validation_span": validation_span,
        "missing_fraction": missing_fraction,
        "max_saturation_run_s": saturation_run,
        "artifact_jump_threshold": artifact_jump,
        "artifact_fraction": artifact_fraction,
    }
    reliable_scale = robust_span >= limits.min_span
    reliable_noise = math.isfinite(noise_sigma) and noise_sigma > 0 and snr >= limits.min_snr
    reliable_polarity = (math.isfinite(polarity_confidence)
                         and polarity_confidence >= limits.min_polarity_confidence)
    selected_scale = robust_span if reliable_scale else limits.population_scale
    selected_noise = noise_sigma if reliable_noise else limits.population_noise_sigma
    selected_polarity = polarity if reliable_polarity else limits.population_polarity
    fallback_fields = tuple(name for name, reliable in (
        ("scale", reliable_scale), ("noise", reliable_noise),
        ("polarity", reliable_polarity),
    ) if not reliable)

    learned = {
        "polarity": polarity,
        "session_offset": wear_median,
        "robust_span": robust_span,
        "noise_sigma": noise_sigma,
        "median_guided_abs_slope_counts_per_s": (
            float(np.median(slopes)) if slopes else math.nan
        ),
        "guided_normalized_slope_per_s": guided_normalized_slope,
        "quiet_normalized_slope_p95_per_s": quiet_slope_p95,
        "slope_separation": slope_separation,
        "suggested_enter_slope_per_s": detector_config.enter_slope_per_s,
        "suggested_exit_slope_per_s": detector_config.exit_slope_per_s,
        "suggested_hold_slope_per_s": detector_config.hold_slope_per_s,
        "drift_ratio": drift_ratio,
        "selected_scale": selected_scale,
        "selected_noise_sigma": selected_noise,
        "selected_polarity": selected_polarity,
        "population_fallback_used": bool(fallback_fields),
        "population_fallback_fields": fallback_fields,
    }
    metrics["population_fallback_used"] = bool(fallback_fields)

    hard_reasons = []
    if missing_fraction > limits.hard_missing_fraction:
        hard_reasons.append("excessive_packet_loss")
    if saturation_run > limits.max_saturation_run_s:
        hard_reasons.append("sustained_adc_saturation")
    if duration >= limits.absolute_min_s and robust_span < limits.hard_min_span:
        hard_reasons.append("no_dynamic_range")
    if duration >= limits.absolute_min_s and artifact_fraction > limits.hard_artifact_fraction:
        hard_reasons.append("severe_motion_artifact")
    if hard_reasons:
        return CalibrationResult("FAIL_REWEAR", False, duration, duration,
                                 tuple(hard_reasons), metrics, learned)

    stage_reasons = []
    if wear_rest_s < limits.min_wear_rest_s:
        stage_reasons.append("need_wear_rest")
    if direction_count < limits.min_guided_phases:
        stage_reasons.append("need_guided_phases")
    if validation_s < limits.min_validation_s:
        stage_reasons.append("need_free_validation")
    if not has_free_validation:
        stage_reasons.append("need_free_breath_stage")
    quality_reasons = []
    if robust_span < limits.min_span:
        quality_reasons.append("insufficient_robust_range")
    if not math.isfinite(snr) or snr < limits.min_snr:
        quality_reasons.append("low_robust_snr")
    if (not math.isfinite(polarity_confidence)
            or polarity_confidence < limits.min_polarity_confidence):
        quality_reasons.append("uncertain_polarity")
    if not math.isfinite(drift_ratio) or drift_ratio > limits.max_drift_ratio:
        quality_reasons.append("excessive_drift")
    if missing_fraction > limits.max_missing_fraction:
        quality_reasons.append("packet_loss_review")
    if not math.isfinite(slope_separation) or slope_separation < 1.25:
        quality_reasons.append("poor_quiet_guided_slope_separation")

    complete = not stage_reasons and not quality_reasons
    early = (duration >= limits.absolute_min_s and complete
             and snr >= limits.early_snr
             and polarity_confidence >= limits.early_polarity_confidence
             and drift_ratio <= limits.early_max_drift_ratio)
    if early:
        return CalibrationResult("PASS_EARLY", True, duration, duration, (),
                                 metrics, learned)
    reasons = tuple(stage_reasons + quality_reasons)
    if duration < limits.absolute_min_s:
        return CalibrationResult("COLLECTING", False, duration,
                                 limits.recommended_min_s, reasons, metrics, learned)
    # Offset/scale/polarity/noise are per-wear nuisance estimates.  Weak cue
    # separation, drift, or uncertain polarity must not train population
    # decision thresholds on this same session or trap a healthy connection in
    # a 180-second loop.  Keep them as warnings and start with population
    # fallbacks where needed.  Only the hard gates above require rewear.
    warnings = tuple(dict.fromkeys(reasons + ("population_fallback",)))
    return CalibrationResult("PASS", True, duration, duration,
                             warnings, metrics, learned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input_path", required=True)
    args = parser.parse_args()
    records, events = replay_evaluate.load_capture_details(args.input_path)
    report = evaluate_calibration(records, events)
    print(f"status={report.status} can_start={report.can_start} "
          f"duration_s={report.duration_s:.1f} suggested_total_s={report.suggested_total_s:.1f}")
    print("reasons=" + (",".join(report.reasons) if report.reasons else "none"))
    for key, value in report.metrics.items():
        text = "n/a" if not isinstance(value, (int, float)) or not math.isfinite(value) else f"{value:.3f}"
        print(f"metric.{key}={text}")
    for key, value in report.learned.items():
        text = (f"{value:.3f}" if isinstance(value, (int, float)) and math.isfinite(value)
                else str(value))
        print(f"learned.{key}={text}")


if __name__ == "__main__":
    main()
