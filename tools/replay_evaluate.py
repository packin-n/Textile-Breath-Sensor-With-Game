"""Replay the current ESP8266 phase algorithm and evaluate against cue timing.

Cue agreement is a workflow diagnostic.  An audio cue records the requested
phase, not the participant's true physiological phase.  It must not be reported
as clinical or physiological classification accuracy.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import statistics
from dataclasses import dataclass

import numpy as np

try:
    from tools.adaptive_phase import AdaptiveConfig, replay_adaptive_algorithm
except ImportError:  # direct execution from tools/
    from adaptive_phase import AdaptiveConfig, replay_adaptive_algorithm


PHASES = ("EX", "HOLD", "IN")


@dataclass(frozen=True)
class FirmwareConfig:
    calibration_s: float = 15.0
    alpha: float = 0.22
    adapt_rate: float = 0.0005
    min_span: float = 12.0
    slope_threshold: float = 0.015
    confirm_samples: int = 2
    raw_increase_is_inhale: bool = False


@dataclass(frozen=True)
class SampleRecord:
    host_s: float
    raw: float
    device_ms: float | None = None


def cue_phase(event: str) -> str | None:
    event = event.upper()
    if event.startswith("INHALE_START"):
        return "IN"
    if event.startswith("EXHALE_START"):
        return "EX"
    if event in ("REST_START", "POST_REST_START"):
        return "HOLD"
    return None


def load_capture_details(path: str):
    records, events = [], []
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            # Standalone marked captures use host_monotonic_s; integrated game
            # session logs use host_monotonic.  Both are monotonic seconds.
            time_text = (row.get("host_monotonic_s")
                         or row.get("host_monotonic")
                         or row.get("elapsed_s") or "")
            if not time_text:
                continue
            timestamp = float(time_text)
            event = (row.get("cue_event") or row.get("event")
                     or row.get("event_name") or "").strip()
            if event:
                events.append((timestamp, event))
            # New marked captures put the latest sensor values on cue rows as a
            # synchronization snapshot.  Never replay that duplicate as a sample.
            if (row.get("row_type") or "").strip().lower() == "cue":
                continue
            raw_text = (row.get("raw") or "").strip()
            if raw_text:
                device_text = (row.get("device_ms") or row.get("t_ms") or "").strip()
                device_ms = float(device_text) if device_text else None
                records.append(SampleRecord(timestamp, float(raw_text), device_ms))
    records.sort(key=lambda item: item.host_s)
    events.sort()
    return records, events


def load_capture(path: str):
    records, events = load_capture_details(path)
    return [(item.host_s, item.raw) for item in records], events


def split_calibration_attempts(records, events):
    """Split an integrated log without mixing retries into one evaluation.

    A standalone capture with no CALIBRATION_START is returned as one session.
    Integrated logs do not currently persist the controller's initial
    REST_START event, so it is reconstructed at CALIBRATION_START.
    """
    starts = [timestamp for timestamp, event in events
              if event.upper() == "CALIBRATION_START"]
    if not starts:
        return [(list(records), list(events))]
    attempts = []
    for index, start in enumerate(starts):
        next_start = starts[index + 1] if index + 1 < len(starts) else math.inf
        end = next((timestamp for timestamp, event in events
                    if start < timestamp < next_start and event.upper() == "END_CUE"),
                   next_start)
        attempt_records = [record for record in records
                           if start <= record.host_s <= end]
        attempt_events = [(timestamp, event) for timestamp, event in events
                          if start <= timestamp <= end]
        if not any(event.upper() == "REST_START" for _, event in attempt_events):
            attempt_events.append((start, "REST_START"))
            attempt_events.sort()
        if attempt_records:
            attempts.append((attempt_records, attempt_events))
    return attempts


def label_samples(samples, events):
    labeled = []
    current = None
    event_index = 0
    for timestamp, raw in samples:
        while event_index < len(events) and events[event_index][0] <= timestamp:
            phase = cue_phase(events[event_index][1])
            if phase is not None:
                current = phase
            if events[event_index][1].upper() == "END_CUE":
                current = None
            event_index += 1
        labeled.append((timestamp, raw, current))
    return labeled


def replay_current_algorithm(samples, config: FirmwareConfig = FirmwareConfig()):
    if not samples:
        return []
    start = samples[0][0]
    filtered = 0.0
    raw_min, raw_max = 1023.0, 0.0
    previous_amp = 0.0
    calibrated = False
    phase_state = "HOLD"
    candidate = "HOLD"
    candidate_count = 0
    output = []

    for timestamp, raw in samples:
        if filtered == 0.0:
            filtered = raw
        filtered = (1.0 - config.alpha) * filtered + config.alpha * raw
        if not calibrated:
            raw_min = min(raw_min, filtered)
            raw_max = max(raw_max, filtered)
            if timestamp - start >= config.calibration_s:
                calibrated = True
                if raw_max - raw_min < config.min_span:
                    raw_max = raw_min + config.min_span
                previous_amp = (filtered - raw_min) / (raw_max - raw_min)
            continue

        if filtered < raw_min:
            raw_min = filtered
        else:
            raw_min += config.adapt_rate * (filtered - raw_min)
        if filtered > raw_max:
            raw_max = filtered
        else:
            raw_max += config.adapt_rate * (filtered - raw_max)

        span = max(config.min_span, raw_max - raw_min)
        amp = max(0.0, min(1.0, (filtered - raw_min) / span))
        slope = amp - previous_amp
        previous_amp = amp
        desired = "HOLD"
        if slope > config.slope_threshold:
            desired = "IN" if config.raw_increase_is_inhale else "EX"
        elif slope < -config.slope_threshold:
            desired = "EX" if config.raw_increase_is_inhale else "IN"

        if desired == phase_state:
            candidate, candidate_count = desired, 0
        elif desired == candidate:
            candidate_count += 1
        else:
            candidate, candidate_count = desired, 1
        if candidate_count >= config.confirm_samples:
            phase_state, candidate_count = candidate, 0
        output.append((timestamp, phase_state, filtered, amp, slope))
    return output


def confusion_and_metrics(labeled, predicted, events, tolerance_s: float = 0.0):
    labels = {timestamp: cue for timestamp, _, cue in labeled}
    transitions = [t for t, event in events if cue_phase(event) is not None]
    pairs = []
    for timestamp, phase, *_ in predicted:
        cue = labels.get(timestamp)
        if cue is None:
            continue
        if tolerance_s and any(abs(timestamp - transition) < tolerance_s for transition in transitions):
            continue
        pairs.append((cue, phase))

    matrix = {actual: {guess: 0 for guess in PHASES} for actual in PHASES}
    for actual, guess in pairs:
        matrix[actual][guess] += 1
    total = len(pairs)
    agreement = sum(matrix[p][p] for p in PHASES) / total if total else math.nan
    active = [(a, p) for a, p in pairs if p != "HOLD" and a in ("IN", "EX")]
    active_agreement = sum(a == p for a, p in active) / len(active) if active else math.nan
    active_pairs = [(a, p) for a, p in pairs if a in ("IN", "EX")]
    coverage = (sum(p != "HOLD" for _, p in active_pairs) / len(active_pairs)
                if active_pairs else math.nan)
    recalls, f1s = [], []
    for phase in PHASES:
        tp = matrix[phase][phase]
        actual = sum(matrix[phase].values())
        predicted_count = sum(matrix[actual_phase][phase] for actual_phase in PHASES)
        if actual:
            recalls.append(tp / actual)
            precision = tp / predicted_count if predicted_count else 0.0
            recall = tp / actual
            f1s.append(2 * precision * recall / (precision + recall)
                       if precision + recall else 0.0)
    return {
        "matrix": matrix,
        "count": total,
        "agreement": agreement,
        "active_direction_agreement": active_agreement,
        "coverage": coverage,
        "balanced_accuracy": statistics.mean(recalls) if recalls else math.nan,
        "macro_f1": statistics.mean(f1s) if f1s else math.nan,
    }


def transition_latencies(predicted, events):
    results = []
    phase_events = [(t, cue_phase(event), event) for t, event in events if cue_phase(event) in ("IN", "EX")]
    for index, (timestamp, target, event) in enumerate(phase_events):
        end = phase_events[index + 1][0] if index + 1 < len(phase_events) else math.inf
        match = next((t for t, phase, *_ in predicted if timestamp <= t < end and phase == target), None)
        results.append((event, None if match is None else match - timestamp))
    return results


def latency_summary(predicted, events):
    latencies = transition_latencies(predicted, events)
    finite = [latency for _, latency in latencies if latency is not None]
    return {
        "latencies_s": finite,
        "transition_detection": len(finite) / len(latencies) if latencies else math.nan,
        "median_latency_s": statistics.median(finite) if finite else math.nan,
        "p95_latency_s": float(np.percentile(finite, 95)) if finite else math.nan,
    }


def state_dynamics(predicted, short_threshold_s: float = 0.5):
    """Summarize temporal stability of discrete predictions."""
    if not predicted:
        return {"flips_per_min": math.nan, "short_state_count": 0,
                "edge_short_state_count": 0,
                "segments": [], "durations": {phase: [] for phase in PHASES}}
    segments = []
    start = predicted[0][0]
    phase = predicted[0][1]
    for row in predicted[1:]:
        timestamp, next_phase = row[0], row[1]
        if next_phase != phase:
            segments.append((start, timestamp, phase, timestamp - start))
            start, phase = timestamp, next_phase
    end = predicted[-1][0]
    segments.append((start, end, phase, max(0.0, end - start)))
    duration_s = max(0.0, end - predicted[0][0])
    durations = {name: [] for name in PHASES}
    for _, _, name, segment_duration in segments:
        durations[name].append(segment_duration)
    interior = segments[1:-1] if len(segments) > 2 else []
    edge_segments = segments[:1] + segments[-1:] if len(segments) > 1 else segments
    return {
        "flips_per_min": ((len(segments) - 1) / (duration_s / 60.0)
                          if duration_s > 0 else math.nan),
        "short_state_count": sum(item[3] < short_threshold_s for item in interior),
        "edge_short_state_count": sum(item[3] < short_threshold_s
                                      for item in edge_segments),
        "segments": segments,
        "durations": durations,
    }


def segmented_behavior(labeled, predicted, events, tolerance_s: float = 0.5):
    """Report HOLD false-active and excess flips against the instructed schedule."""
    labels = {timestamp: phase for timestamp, _, phase in labeled}
    transitions = [t for t, event in events if cue_phase(event) is not None]
    aligned = [(row[0], labels.get(row[0]), row[1]) for row in predicted
               if labels.get(row[0]) is not None
               and not any(abs(row[0] - transition) < tolerance_s
                           for transition in transitions)]
    rest = [(t, pred) for t, actual, pred in aligned if actual == "HOLD"]
    active = [(t, actual, pred) for t, actual, pred in aligned
              if actual in ("EX", "IN")]
    rest_false_active = (sum(pred != "HOLD" for _, pred in rest) / len(rest)
                         if rest else math.nan)

    expected_active_flips = 0
    observed_active_flips = 0
    for previous, current in zip(active, active[1:]):
        if current[1] != previous[1]:
            expected_active_flips += 1
        if current[2] != previous[2]:
            observed_active_flips += 1
    duration_s = (aligned[-1][0] - aligned[0][0]) if len(aligned) >= 2 else math.nan
    excess = observed_active_flips - expected_active_flips
    minutes = duration_s / 60.0 if math.isfinite(duration_s) and duration_s > 0 else math.nan
    phase_events = [(t, cue_phase(event), event) for t, event in events
                    if cue_phase(event) is not None]
    end_cue = next((t for t, event in events if event.upper() == "END_CUE"), None)
    rest_intervals = {}
    for index, (start, phase, event) in enumerate(phase_events):
        if phase != "HOLD":
            continue
        interval_end = (phase_events[index + 1][0]
                        if index + 1 < len(phase_events) else end_cue)
        if interval_end is None:
            continue
        values = [row[1] for row in predicted
                  if start + tolerance_s <= row[0] < interval_end - tolerance_s]
        rest_intervals[event] = (sum(value != "HOLD" for value in values) / len(values)
                                 if values else math.nan)
    return {
        "rest_false_active_rate": rest_false_active,
        "rest_sample_count": len(rest),
        "rest_interval_nonhold_rates": rest_intervals,
        "expected_active_flips": expected_active_flips,
        "observed_active_flips": observed_active_flips,
        "excess_active_flips": excess,
        "expected_active_flips_per_min": (expected_active_flips / minutes
                                          if math.isfinite(minutes) else math.nan),
        "observed_active_flips_per_min": (observed_active_flips / minutes
                                          if math.isfinite(minutes) else math.nan),
        "excess_active_flips_per_min": (
            excess / minutes if math.isfinite(minutes) else math.nan
        ),
    }


def estimate_bpm(samples) -> float:
    if len(samples) < 30:
        return math.nan
    t = np.array([item[0] for item in samples], dtype=float)
    y = np.array([item[1] for item in samples], dtype=float)
    dt = float(np.median(np.diff(t)))
    if not math.isfinite(dt) or dt <= 0:
        return math.nan
    grid = np.arange(t[0], t[-1], dt)
    if len(grid) < 30:
        return math.nan
    signal = np.interp(grid, t, y)
    signal -= np.polyval(np.polyfit(grid - grid[0], signal, 1), grid - grid[0])
    signal -= signal.mean()
    min_lag = max(1, int(2.5 / dt))
    max_lag = min(len(signal) - 2, int(20.0 / dt))
    scores = []
    for lag in range(min_lag, max_lag + 1):
        left, right = signal[:-lag], signal[lag:]
        denom = np.linalg.norm(left) * np.linalg.norm(right)
        scores.append(float(np.dot(left, right) / denom) if denom else -1.0)
    if not scores:
        return math.nan
    best_lag = min_lag + int(np.argmax(scores))
    return 60.0 / (best_lag * dt)


def sample_timing(samples):
    """Return sampling integrity diagnostics from host monotonic timestamps."""
    if len(samples) < 2:
        return {"rate_hz": math.nan, "max_gap_s": math.nan, "large_gaps": 0,
                "estimated_missing_samples": 0}
    intervals = np.diff([item[0] for item in samples])
    median = float(np.median(intervals))
    # At 10 Hz this is 0.2 s; the relative rule also works at other rates.
    large_gap_threshold = max(0.15, 2.0 * median)
    return {
        "rate_hz": 1.0 / median if median > 0 else math.nan,
        "max_gap_s": float(np.max(intervals)),
        "large_gaps": int(np.sum(intervals > large_gap_threshold)),
        "estimated_missing_samples": int(sum(
            max(0, round(interval / median) - 1) for interval in intervals
            if interval > large_gap_threshold
        )),
    }


def signal_drift(samples):
    """Robust-ish endpoint drift plus linear trend in raw counts/minute."""
    if len(samples) < 3:
        return {"endpoint_counts": math.nan, "trend_counts_per_min": math.nan}
    times = np.array([item[0] for item in samples], dtype=float)
    values = np.array([item[1] for item in samples], dtype=float)
    duration = times[-1] - times[0]
    edge_s = min(10.0, max(duration * 0.1, 0.1))
    first = values[times <= times[0] + edge_s]
    last = values[times >= times[-1] - edge_s]
    trend = np.polyfit(times - times[0], values, 1)[0] * 60.0
    return {
        "endpoint_counts": float(np.median(last) - np.median(first)),
        "trend_counts_per_min": float(trend),
    }


def device_timing(records):
    """Estimate device clock drift and packet loss when device_ms is available."""
    pairs = [(item.host_s, item.device_ms / 1000.0) for item in records
             if item.device_ms is not None]
    if len(pairs) < 3:
        return {"clock_drift_ppm": math.nan, "device_missing_samples": math.nan}
    host = np.array([p[0] for p in pairs])
    device = np.array([p[1] for p in pairs])
    # Unwrap a single 32-bit millisecond rollover if present.
    for index in range(1, len(device)):
        if device[index] < device[index - 1] - 1000.0:
            device[index:] += 2**32 / 1000.0
    host_elapsed = host - host[0]
    device_elapsed = device - device[0]
    rate = np.polyfit(host_elapsed, device_elapsed, 1)[0]
    intervals = np.diff(device_elapsed)
    positive = intervals[intervals > 0]
    if len(positive) == 0:
        missing = math.nan
    else:
        # Lower quartile resists inflating the nominal period when a short
        # recording contains one or more multi-period gaps.
        nominal = float(np.percentile(positive, 25))
        missing = int(sum(max(0, round(value / nominal) - 1) for value in positive))
    return {"clock_drift_ppm": float((rate - 1.0) * 1e6),
            "device_missing_samples": missing}


def instructed_bpm(events) -> float:
    """Requested pace inferred from consecutive exhale starts; not measured BPM."""
    starts = [timestamp for timestamp, event in events
              if event.upper().startswith("EXHALE_START")]
    intervals = np.diff(starts)
    intervals = intervals[intervals > 0]
    return 60.0 / float(np.median(intervals)) if len(intervals) else math.nan


def scored_start_time(events, practice_cycles: int = 1):
    """Time of the first cue of cycle ``practice_cycles + 1``.

    Legacy captures start each cycle with EXHALE_START_n; inhale-first
    captures (``marked_capture.py --first-phase in``) with INHALE_START_n.
    Returns None when the capture has no such cycle.
    """
    targets = {f"EXHALE_START_{practice_cycles + 1}", f"INHALE_START_{practice_cycles + 1}"}
    return min((timestamp for timestamp, event in events if event.upper() in targets),
               default=None)


def evaluation_subset(labeled, predicted, events, practice_cycles: int):
    """Exclude pre-scored practice cycles without deleting them from the log."""
    if practice_cycles <= 0:
        return labeled, predicted, events, None
    cutoff = scored_start_time(events, practice_cycles)
    if cutoff is None:
        raise ValueError(f"capture has no cycle {practice_cycles + 1}; "
                         "cannot exclude practice cycles")
    return ([item for item in labeled if item[0] >= cutoff],
            [item for item in predicted if item[0] >= cutoff],
            [item for item in events if item[0] >= cutoff], cutoff)


def candidate_threshold_evidence(predicted, events):
    """Describe a noise-derived entry-threshold range from final instructed rest.

    This is diagnostic evidence, not automatic tuning.  Two seconds after the
    post-rest cue and the last half-second are excluded to avoid transitions.
    """
    start = next((t for t, event in events if event.upper() == "POST_REST_START"), None)
    end = next((t for t, event in events if event.upper() == "END_CUE"), None)
    if start is None or end is None or end - start <= 3.0:
        return None
    quiet_slopes = [abs(item[-1]) for item in predicted
                    if start + 2.0 <= item[0] <= end - 0.5]
    if len(quiet_slopes) < 10:
        return None
    quiet_p95 = float(np.percentile(quiet_slopes, 95))
    lower = max(0.15, 1.10 * quiet_p95)
    upper = min(0.75, 1.50 * quiet_p95)
    return {"quiet_abs_slope_p95": quiet_p95,
            "suggested_enter_low": lower,
            "suggested_enter_high": max(lower, upper)}


def scan_candidate_configs(samples, labeled, events, tolerance_s: float = 0.5):
    """Small predeclared sensitivity grid; never treats one capture as validation."""
    rows = []
    for window_s, enter, exit_ratio, dwell_s in itertools.product(
        (0.6, 0.8, 1.0), (0.20, 0.35, 0.50, 0.75), (0.35, 0.50),
        (0.60, 0.70, 0.80),
    ):
        config = AdaptiveConfig(
            slope_window_s=window_s,
            enter_slope_per_s=enter,
            exit_slope_per_s=enter * exit_ratio,
            min_dwell_s=dwell_s,
        )
        predicted = replay_adaptive_algorithm(samples, config)
        metrics = confusion_and_metrics(labeled, predicted, events, tolerance_s)
        rows.append({"window_s": window_s, "enter": enter,
                     "exit_ratio": exit_ratio, "dwell_s": dwell_s, **metrics})
    return sorted(rows, key=lambda row: (
        row["balanced_accuracy"], row["macro_f1"], row["coverage"]
    ), reverse=True)


def _fmt(value: float) -> str:
    return "n/a" if not math.isfinite(value) else f"{value:.3f}"


def print_algorithm_report(name, labeled, predicted, events, tolerances) -> None:
    print(f"\n=== {name} ===")
    dynamics = state_dynamics(predicted)
    print(f"flips_per_min={_fmt(dynamics['flips_per_min'])} "
          f"short_states_lt_0.5s={dynamics['short_state_count']} "
          f"edge_censored_short={dynamics['edge_short_state_count']}")
    for phase in PHASES:
        durations = dynamics["durations"][phase]
        if durations:
            print(f"  {phase}_duration_s: n={len(durations)} "
                  f"p10={_fmt(float(np.percentile(durations, 10)))} "
                  f"median={_fmt(float(np.median(durations)))} "
                  f"p90={_fmt(float(np.percentile(durations, 90)))}")
    for tolerance in tolerances:
        metrics = confusion_and_metrics(labeled, predicted, events, tolerance)
        print(f"\ntolerance_s={tolerance:g} n={metrics['count']} "
              f"agreement={_fmt(metrics['agreement'])} "
              f"balanced_accuracy={_fmt(metrics['balanced_accuracy'])} "
              f"macro_f1={_fmt(metrics['macro_f1'])} "
              f"active_coverage={_fmt(metrics['coverage'])} "
              f"active_direction_agreement={_fmt(metrics['active_direction_agreement'])}")
        print("actual\\pred," + ",".join(PHASES))
        for actual in PHASES:
            print(actual + "," + ",".join(
                str(metrics["matrix"][actual][guess]) for guess in PHASES
            ))

    latencies = transition_latencies(predicted, events)
    finite = [latency for _, latency in latencies if latency is not None]
    print("\ncue_to_first_matching_prediction_s:")
    for event, latency in latencies:
        print(f"  {event}: {'not detected' if latency is None else f'{latency:.3f}'}")
    if finite:
        print(f"  median={statistics.median(finite):.3f}; "
              f"p95={np.percentile(finite, 95):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--tolerances", default="0,0.5,1.0")
    parser.add_argument("--calibration-s", type=float, default=15.0)
    parser.add_argument("--practice-cycles", type=int, default=0,
                        help="Also report a predeclared view starting at cycle N+1")
    parser.add_argument("--scan-candidate", action="store_true",
                        help="Print a bounded offline sensitivity grid (not validation)")
    parser.add_argument("--candidate-enter", type=float, default=None,
                        help="Predeclared offline entry threshold; exit is 0.35x")
    args = parser.parse_args()

    records, events = load_capture_details(args.input_path)
    samples = [(item.host_s, item.raw) for item in records]
    config = FirmwareConfig(calibration_s=args.calibration_s)
    current = replay_current_algorithm(samples, config)
    candidate_config = AdaptiveConfig()
    if args.candidate_enter is not None:
        if args.candidate_enter <= 0:
            parser.error("--candidate-enter must be positive")
        candidate_config = AdaptiveConfig(
            enter_slope_per_s=args.candidate_enter,
            exit_slope_per_s=args.candidate_enter * 0.35,
        )
    candidate = replay_adaptive_algorithm(samples, candidate_config)
    labeled = label_samples(samples, events)
    tolerances = [float(value) for value in args.tolerances.split(",")]

    print("IMPORTANT: cue agreement is not physiological ground-truth accuracy.")
    print(f"samples={len(samples)} events={len(events)} "
          f"current_outputs={len(current)} candidate_outputs={len(candidate)}")
    print(f"candidate_config=window:{candidate_config.slope_window_s:.3f}s "
          f"enter:{candidate_config.enter_slope_per_s:.3f}/s "
          f"exit:{candidate_config.exit_slope_per_s:.3f}/s "
          f"active_confirm:{candidate_config.active_confirm_s:.3f}s "
          f"hold_confirm:{candidate_config.hold_confirm_s:.3f}s "
          f"active_dwell:{candidate_config.min_dwell_s:.3f}s "
          f"hold_dwell:{candidate_config.min_hold_dwell_s:.3f}s")
    timing = sample_timing(samples)
    print(f"sample_rate_hz={_fmt(timing['rate_hz'])} max_gap_s={_fmt(timing['max_gap_s'])} "
          f"large_gaps={timing['large_gaps']} "
          f"host_estimated_missing={timing['estimated_missing_samples']}")
    device = device_timing(records)
    print(f"device_clock_drift_ppm={_fmt(device['clock_drift_ppm'])} "
          f"device_estimated_missing={_fmt(device['device_missing_samples'])}")
    drift = signal_drift(samples)
    print(f"raw_endpoint_drift_counts={_fmt(drift['endpoint_counts'])} "
          f"raw_trend_counts_per_min={_fmt(drift['trend_counts_per_min'])}")
    measured_bpm = estimate_bpm(samples)
    target_bpm = instructed_bpm(events)
    bpm_error = abs(measured_bpm - target_bpm)
    print(f"estimated_bpm={_fmt(measured_bpm)} instructed_bpm={_fmt(target_bpm)} "
          f"absolute_bpm_error={_fmt(bpm_error)}")
    print_algorithm_report("current firmware replay", labeled, current, events, tolerances)
    print_algorithm_report("adaptive candidate (offline only)", labeled, candidate, events, tolerances)
    evidence = candidate_threshold_evidence(candidate, events)
    if evidence:
        print("\ncandidate threshold evidence from final instructed-rest window:")
        print(f"  quiet_abs_normalized_slope_p95="
              f"{_fmt(evidence['quiet_abs_slope_p95'])}/s")
        print(f"  provisional_enter_range="
              f"{_fmt(evidence['suggested_enter_low'])}.."
              f"{_fmt(evidence['suggested_enter_high'])}/s")
        print("  This range is a noise-margin diagnostic, not a fitted optimum.")

    if args.practice_cycles:
        view_labeled, view_candidate, view_events, cutoff = evaluation_subset(
            labeled, candidate, events, args.practice_cycles
        )
        _, view_current, _, _ = evaluation_subset(
            labeled, current, events, args.practice_cycles
        )
        print(f"\nPRACTICE-SENSITIVITY VIEW: excluded first {args.practice_cycles} "
              f"cycle(s), scoring starts at {cutoff:.3f}s.")
        print_algorithm_report("current firmware replay (post-practice)",
                               view_labeled, view_current, view_events, tolerances)
        print_algorithm_report("adaptive candidate (post-practice)",
                               view_labeled, view_candidate, view_events, tolerances)
    else:
        view_labeled, view_events = labeled, events

    if args.scan_candidate:
        # Use the same predeclared practice view, if requested, for all grid rows.
        rows = scan_candidate_configs(samples, view_labeled, view_events)
        print("\nOFFLINE SENSITIVITY GRID (top 8 of 72; one capture cannot validate):")
        print("balanced_accuracy,macro_f1,coverage,window_s,enter,exit_ratio,dwell_s")
        for row in rows[:8]:
            print(",".join(_fmt(row[key]) for key in (
                "balanced_accuracy", "macro_f1", "coverage", "window_s",
                "enter", "exit_ratio", "dwell_s",
            )))
    print("Latency is measured from the instruction cue, not actual physiological onset.")


if __name__ == "__main__":
    main()
