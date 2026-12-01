"""Cross-session BreathRing evidence report and initialization quality gates.

Cue labels remain instructed actions, not physiological ground truth.  Gates
measure whether a recording is usable for algorithm comparison; they do not
measure health, breathing ability, or clinical validity.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, asdict
from pathlib import Path
import statistics

import numpy as np

try:
    from tools.adaptive_phase import AdaptiveConfig, replay_adaptive_algorithm
    from tools import replay_evaluate
except ImportError:  # direct execution from tools/
    from adaptive_phase import AdaptiveConfig, replay_adaptive_algorithm
    import replay_evaluate


@dataclass(frozen=True)
class QualityLimits:
    min_duration_s: float = 60.0
    max_missing_fraction: float = 0.02
    max_saturation_run_s: float = 1.0
    min_effective_span: float = 12.0
    min_snr: float = 5.0
    min_direction_consistency: float = 0.875
    max_drift_ratio: float = 0.50
    min_rest_step_limit: float = 3.0
    rest_step_sigma_multiplier: float = 4.0


def _phase_intervals(events):
    phase_events = [(t, replay_evaluate.cue_phase(event), event)
                    for t, event in events
                    if replay_evaluate.cue_phase(event) is not None]
    end_time = next((t for t, event in events if event.upper() == "END_CUE"), None)
    intervals = []
    for index, (start, phase, event) in enumerate(phase_events):
        end = (phase_events[index + 1][0]
               if index + 1 < len(phase_events) else end_time)
        if end is not None and end > start:
            intervals.append((start, end, phase, event))
    return intervals


def _values(samples, start, end):
    return [raw for timestamp, raw in samples if start <= timestamp < end]


def _median_window(samples, start, end):
    values = _values(samples, start, end)
    return float(np.median(values)) if values else math.nan


def _direction_changes(samples, intervals, practice_cycles: int):
    changes = {"EX": [], "IN": []}
    for start, end, phase, event in intervals:
        if phase not in changes:
            continue
        suffix = event.rsplit("_", 1)[-1]
        cycle = int(suffix) if suffix.isdigit() else 0
        if cycle <= practice_cycles or end - start < 2.0:
            continue
        first = _median_window(samples, start + 0.5, min(end, start + 1.5))
        last = _median_window(samples, max(start, end - 1.5), end - 0.5)
        if math.isfinite(first) and math.isfinite(last):
            changes[phase].append(last - first)
    return changes


def _rest_stats(samples, intervals):
    stats = []
    for start, end, phase, event in intervals:
        if phase != "HOLD" or end - start <= 3.0:
            continue
        quiet_start, quiet_end = start + 2.0, end - 0.5
        values = _values(samples, quiet_start, quiet_end)
        if len(values) < 10:
            continue
        differences = np.diff(values)
        diff_median = float(np.median(differences))
        # Convert first-difference MAD to an approximate per-sample sigma.
        sigma = (1.4826 * float(np.median(np.abs(differences - diff_median)))
                 / math.sqrt(2.0))
        midpoint = (quiet_start + quiet_end) / 2.0
        first_half = _median_window(samples, quiet_start, midpoint)
        second_half = _median_window(samples, midpoint, quiet_end)
        stats.append({
            "event": event,
            "median": float(np.median(values)),
            "span": float(np.percentile(values, 95) - np.percentile(values, 5)),
            "sigma": sigma,
            "step": second_half - first_half,
        })
    return stats


def _breathing_noise_sigma(values):
    """Per-sample noise from second differences of breathing samples."""
    if len(values) < 12:
        return math.nan
    second = np.diff(np.asarray(values, dtype=float), n=2)
    centre = float(np.median(second))
    return 1.4826 * float(np.median(np.abs(second - centre))) / math.sqrt(6.0)


def _max_saturation_run(samples, low=1.0, high=1022.0):
    longest = current_start = previous_t = None
    for timestamp, raw in samples:
        saturated = raw <= low or raw >= high
        if saturated:
            if current_start is None:
                current_start = timestamp
            previous_t = timestamp
            longest = max(longest or 0.0, previous_t - current_start)
        else:
            current_start = previous_t = None
    return float(longest or 0.0)


def assess_quality(records, events, practice_cycles=1,
                   limits: QualityLimits = QualityLimits()):
    samples = [(record.host_s, record.raw) for record in records]
    if len(samples) < 2:
        raise ValueError("quality assessment requires at least two raw samples")
    intervals = _phase_intervals(events)
    changes = _direction_changes(samples, intervals, practice_cycles)
    rests = _rest_stats(samples, intervals)

    scored_start = replay_evaluate.scored_start_time(events, practice_cycles)
    if scored_start is None:
        scored_start = samples[0][0]
    scored_end = next((t for t, event in events
                       if event.upper() == "POST_REST_START"), samples[-1][0])
    active_values = _values(samples, scored_start, scored_end)
    # Whole-session P5-P95 is deliberately used for the wearable's available
    # robust range.  The scored-only span is also retained for diagnostics.
    all_values = [raw for _, raw in samples]
    effective_span = float(np.percentile(all_values, 95) - np.percentile(all_values, 5))
    scored_span = (float(np.percentile(active_values, 95)
                         - np.percentile(active_values, 5))
                   if active_values else math.nan)
    rest_span = max((item["span"] for item in rests), default=math.nan)
    rest_sigma = max((item["sigma"] for item in rests), default=math.nan)
    noise_source = "rest_first_difference"
    if not rests:
        # Hold-free protocols have no quiet rest: estimate sensor noise from
        # the scored breathing with second differences, which cancel the slow
        # (near-linear) respiratory trend.  Reported under its own name.
        rest_sigma = _breathing_noise_sigma(active_values)
        noise_source = "breathing_second_difference"
    # A first-difference MAD suppresses slow respiration and baseline motion;
    # those are assessed separately by rest span, step and drift.
    snr = (effective_span / max(rest_sigma, 1.0)
           if math.isfinite(effective_span) and math.isfinite(rest_sigma) else math.nan)

    ex_consistency = (sum(change > 0 for change in changes["EX"]) / len(changes["EX"])
                      if changes["EX"] else math.nan)
    in_consistency = (sum(change < 0 for change in changes["IN"]) / len(changes["IN"])
                      if changes["IN"] else math.nan)
    drift_counts = (rests[-1]["median"] - rests[0]["median"]
                    if len(rests) >= 2 else math.nan)
    drift_ratio = (abs(drift_counts) / effective_span
                   if math.isfinite(drift_counts) and effective_span > 0 else math.nan)
    final_rest_step = rests[-1]["step"] if rests else math.nan
    reference_sigma = rests[0]["sigma"] if rests else math.nan
    rest_step_limit = max(limits.min_rest_step_limit,
                          limits.rest_step_sigma_multiplier * reference_sigma)

    host_timing = replay_evaluate.sample_timing(samples)
    device_timing = replay_evaluate.device_timing(records)
    host_missing = host_timing["estimated_missing_samples"]
    device_missing = device_timing["device_missing_samples"]
    missing = max(host_missing, device_missing if math.isfinite(device_missing) else 0)
    missing_fraction = missing / (len(samples) + missing) if samples else math.nan
    duration = samples[-1][0] - samples[0][0]
    saturation_run = _max_saturation_run(samples)

    checks = {
        "duration": duration >= limits.min_duration_s,
        "missing": missing_fraction <= limits.max_missing_fraction,
        "saturation": saturation_run <= limits.max_saturation_run_s,
        "effective_span": effective_span >= limits.min_effective_span,
        "snr": snr >= limits.min_snr,
        "ex_direction": ex_consistency >= limits.min_direction_consistency,
        "in_direction": in_consistency >= limits.min_direction_consistency,
        "drift": drift_ratio <= limits.max_drift_ratio,
        "final_rest_step": abs(final_rest_step) <= rest_step_limit,
    }
    if not rests:
        # Drift and final-rest step are defined between rest windows; a
        # hold-free protocol has none, so they are not applicable (not failed).
        del checks["drift"], checks["final_rest_step"]
    return {
        "pass": all(checks.values()),
        "noise_source": noise_source,
        "not_applicable": [] if rests else ["drift", "final_rest_step"],
        "checks": checks,
        "limits": asdict(limits),
        "duration_s": duration,
        "sample_count": len(samples),
        "missing_fraction": missing_fraction,
        "max_saturation_run_s": saturation_run,
        "effective_span": effective_span,
        "scored_span": scored_span,
        "rest_span": rest_span,
        "rest_sigma": rest_sigma,
        "snr": snr,
        "ex_direction_consistency": ex_consistency,
        "in_direction_consistency": in_consistency,
        "ex_changes": changes["EX"],
        "in_changes": changes["IN"],
        "drift_counts": drift_counts,
        "drift_ratio": drift_ratio,
        "final_rest_step": final_rest_step,
        "rest_step_limit": rest_step_limit,
        "rest_windows": rests,
    }


def algorithm_metrics(samples, events, practice_cycles, candidate_enters,
                      tolerance_s=0.5):
    labeled = replay_evaluate.label_samples(samples, events)
    current = replay_evaluate.replay_current_algorithm(samples)
    view_labeled, view_current, view_events, _ = replay_evaluate.evaluation_subset(
        labeled, current, events, practice_cycles
    )
    results = {"current": replay_evaluate.confusion_and_metrics(
        view_labeled, view_current, view_events, tolerance_s
    )}
    results["current"].update(replay_evaluate.state_dynamics(view_current))
    results["current"].update(replay_evaluate.latency_summary(view_current, view_events))
    results["current"].update(replay_evaluate.segmented_behavior(
        view_labeled, view_current, view_events, tolerance_s
    ))
    full_segments = replay_evaluate.segmented_behavior(labeled, current, events,
                                                       tolerance_s)
    for key in ("rest_false_active_rate", "rest_sample_count",
                "rest_interval_nonhold_rates"):
        results["current"][key] = full_segments[key]
    for enter in candidate_enters:
        config = AdaptiveConfig(enter_slope_per_s=enter,
                                exit_slope_per_s=enter * 0.35)
        predicted = replay_adaptive_algorithm(samples, config)
        _, view_predicted, _, _ = replay_evaluate.evaluation_subset(
            labeled, predicted, events, practice_cycles
        )
        results[f"candidate_{enter:.2f}"] = replay_evaluate.confusion_and_metrics(
            view_labeled, view_predicted, view_events, tolerance_s
        )
        results[f"candidate_{enter:.2f}"].update(
            replay_evaluate.state_dynamics(view_predicted)
        )
        results[f"candidate_{enter:.2f}"].update(
            replay_evaluate.latency_summary(view_predicted, view_events)
        )
        results[f"candidate_{enter:.2f}"].update(
            replay_evaluate.segmented_behavior(
                view_labeled, view_predicted, view_events, tolerance_s
            )
        )
        full_segments = replay_evaluate.segmented_behavior(labeled, predicted, events,
                                                           tolerance_s)
        for key in ("rest_false_active_rate", "rest_sample_count",
                    "rest_interval_nonhold_rates"):
            results[f"candidate_{enter:.2f}"][key] = full_segments[key]
    return results


def aggregate_sessions(session_results):
    names = list(next(iter(session_results.values()))["algorithms"])
    aggregate = {}
    for name in names:
        values = [result["algorithms"][name]["balanced_accuracy"]
                  for result in session_results.values()]
        current_values = [result["algorithms"]["current"]["balanced_accuracy"]
                          for result in session_results.values()]
        deltas = [value - current for value, current in zip(values, current_values)]
        aggregate[name] = {
            "mean_delta_vs_current": statistics.mean(deltas),
            "session_deltas_vs_current": deltas,
        }
        for metric in ("balanced_accuracy", "macro_f1", "coverage"):
            metric_values = [result["algorithms"][name][metric]
                             for result in session_results.values()]
            aggregate[name].update({
                f"mean_{metric}": statistics.mean(metric_values),
                f"sd_{metric}": (statistics.stdev(metric_values)
                                  if len(metric_values) > 1 else 0.0),
                f"min_{metric}": min(metric_values),
                f"max_{metric}": max(metric_values),
                f"range_{metric}": max(metric_values) - min(metric_values),
            })
        flip_values = [result["algorithms"][name]["flips_per_min"]
                       for result in session_results.values()]
        aggregate[name]["mean_flips_per_min"] = statistics.mean(flip_values)
        aggregate[name]["total_short_state_count"] = sum(
            result["algorithms"][name]["short_state_count"]
            for result in session_results.values()
        )
        aggregate[name]["duration_summary"] = {}
        for phase in replay_evaluate.PHASES:
            durations = [duration
                         for result in session_results.values()
                         for duration in result["algorithms"][name]["durations"][phase]]
            aggregate[name]["duration_summary"][phase] = {
                "count": len(durations),
                "p10": float(np.percentile(durations, 10)) if durations else math.nan,
                "median": float(np.median(durations)) if durations else math.nan,
                "p90": float(np.percentile(durations, 90)) if durations else math.nan,
            }
        latencies = [latency
                     for result in session_results.values()
                     for latency in result["algorithms"][name]["latencies_s"]]
        aggregate[name]["latency_summary"] = {
            "count": len(latencies),
            "median": float(np.median(latencies)) if latencies else math.nan,
            "p95": float(np.percentile(latencies, 95)) if latencies else math.nan,
        }
        aggregate[name]["mean_rest_false_active_rate"] = statistics.mean(
            result["algorithms"][name]["rest_false_active_rate"]
            for result in session_results.values()
        )
        aggregate[name]["total_excess_active_flips"] = sum(
            result["algorithms"][name]["excess_active_flips"]
            for result in session_results.values()
        )
    return aggregate


def _fmt(value):
    return "n/a" if not isinstance(value, (int, float)) or not math.isfinite(value) else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="paths", action="append", required=True,
                        help="CSV path; repeat once per session")
    parser.add_argument("--practice-cycles", type=int, default=1)
    parser.add_argument("--candidate-enters", default="0.20,0.35,0.50")
    parser.add_argument("--tolerance", type=float, default=0.5)
    args = parser.parse_args()
    enters = [float(value) for value in args.candidate_enters.split(",")]

    sessions = {}
    for path_text in args.paths:
        records, events = replay_evaluate.load_capture_details(path_text)
        samples = [(record.host_s, record.raw) for record in records]
        sessions[Path(path_text).name] = {
            "quality": assess_quality(records, events, args.practice_cycles),
            "algorithms": algorithm_metrics(samples, events, args.practice_cycles,
                                            enters, args.tolerance),
        }

    print("IMPORTANT: cues are instructed actions, not physiological ground truth.")
    print("Quality gates determine recording usability, not participant health.")
    for name, result in sessions.items():
        quality = result["quality"]
        failed = [key for key, passed in quality["checks"].items() if not passed]
        print(f"\n{name}: quality={'PASS' if quality['pass'] else 'REVIEW'} "
              f"failed={','.join(failed) if failed else 'none'}")
        print(f"  span={_fmt(quality['effective_span'])} "
              f"rest_span={_fmt(quality['rest_span'])} snr={_fmt(quality['snr'])} "
              f"EX_direction={_fmt(quality['ex_direction_consistency'])} "
              f"IN_direction={_fmt(quality['in_direction_consistency'])}")
        print(f"  missing={_fmt(quality['missing_fraction'])} "
              f"saturation_run_s={_fmt(quality['max_saturation_run_s'])} "
              f"drift_ratio={_fmt(quality['drift_ratio'])} "
              f"final_rest_step={_fmt(quality['final_rest_step'])} "
              f"step_limit={_fmt(quality['rest_step_limit'])}")
        for algorithm, metrics in result["algorithms"].items():
            print(f"  {algorithm}: BA={_fmt(metrics['balanced_accuracy'])} "
                  f"macro_F1={_fmt(metrics['macro_f1'])} "
                  f"coverage={_fmt(metrics['coverage'])} "
                  f"flips/min={_fmt(metrics['flips_per_min'])} "
                  f"short<0.5s={metrics['short_state_count']} "
                  f"latency_med={_fmt(metrics['median_latency_s'])} "
                  f"latency_p95={_fmt(metrics['p95_latency_s'])} "
                  f"REST_false_active={_fmt(metrics['rest_false_active_rate'])} "
                  f"excess_active_flips={metrics['excess_active_flips']}")
            print("    duration_median_s=" + ",".join(
                f"{phase}:{_fmt(float(np.median(metrics['durations'][phase])))}"
                if metrics["durations"][phase] else f"{phase}:n/a"
                for phase in replay_evaluate.PHASES
            ))
            print("    instructed_REST_nonHOLD=" + ",".join(
                f"{event}:{_fmt(rate)}"
                for event, rate in metrics["rest_interval_nonhold_rates"].items()
            ))

    print("\nSESSION-EQUAL AGGREGATE:")
    for algorithm, metrics in aggregate_sessions(sessions).items():
        print(f"  {algorithm}: mean_BA={_fmt(metrics['mean_balanced_accuracy'])} "
              f"sd={_fmt(metrics['sd_balanced_accuracy'])} "
              f"range={_fmt(metrics['range_balanced_accuracy'])} "
              f"mean_macro_F1={_fmt(metrics['mean_macro_f1'])} "
              f"mean_coverage={_fmt(metrics['mean_coverage'])} "
              f"mean_flips/min={_fmt(metrics['mean_flips_per_min'])} "
              f"short_total={metrics['total_short_state_count']} "
              f"REST_false_active={_fmt(metrics['mean_rest_false_active_rate'])} "
              f"excess_active_flips={metrics['total_excess_active_flips']} "
              f"mean_delta_vs_current={_fmt(metrics['mean_delta_vs_current'])}")
        for phase, duration in metrics["duration_summary"].items():
            print(f"    {phase}_duration_s: n={duration['count']} "
                  f"p10={_fmt(duration['p10'])} median={_fmt(duration['median'])} "
                  f"p90={_fmt(duration['p90'])}")
        latency = metrics["latency_summary"]
        print(f"    latency_s: n={latency['count']} median={_fmt(latency['median'])} "
              f"p95={_fmt(latency['p95'])}")


if __name__ == "__main__":
    main()
