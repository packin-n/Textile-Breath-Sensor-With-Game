"""Rhythm evaluation: matching and metrics (plan 7.2-7.3, ``rhythm-metrics-v2``).

``evaluate(evidence)`` is a pure function of a run's recorded evidence: belt
samples (belt time, epoch, arrival time, raw, frozen-detector phase), the run
clock (when target time ran, in PC time), the input-source spans and the
target plan.  It reads no pixels, window size, frame rate, character or
animation setting (rule 2), so the live game and ``tools/rhythm_replay.py``
produce the same result from the same evidence.

Time bases.  Each belt epoch maps to PC time by one fixed offset (the minimum
observed arrival - belt time, ``device-time-v1``).  PC time maps to run target
time through the clock segments the session recorded (target time runs only
while the run runs; it stops for previews and pauses and rewinds on resume).

Evaluation units.  A unit is one clock segment cut at device resets, gaps,
timestamp-less packets and source changes; only belt-driven units are
evaluated (keys are practice, never breathing evidence).  Matching never
crosses a unit (7.2).  A unit may borrow up to one matching window of evidence
before a segment start (after a preview / resume) and after a stage end or
the run end, but never across a pause.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, replace

from core.contracts import METRICS_ID, METRICS_V1_ID, PIPELINE_IDS, Phase, Source, TargetPhase
from core.perception import extract_events
from core.timeline import target_timeline

NOMINAL_PERIOD_S = 0.1
MIN_CYCLE_COVERAGE = 0.80     # valid-sample time / target time for a cycle to be evaluable
MIN_RUN_CYCLES = 3            # run summary needs this many evaluated cycles ...
MIN_RUN_COVERAGE = 0.80       # ... and this valid-sample coverage
EXTENDABLE_ENDS = ("stage_end", "finish")
# Signal-quality evidence (rule 6), decided from the logged raw samples alone:
OPEN_CONTACT_RAW = 1023.0     # ADC at full scale: the contact is open (P0x dropouts read 1024)
SPIKE_MIN_ADC = 8.0           # a spike departs from its 5-sample median by more than this ...
SPIKE_MAD_FACTOR = 6.0        # ... and more than 6 x the epoch's median absolute departure
WEAR_LIMIT_MIN = 25.0         # spikes and degradation measured after ~25 min of wear (plan Section 2)


def matching_window_s(inhale_s: float, hold_s: float, exhale_s: float, metrics: str = METRICS_ID) -> float:
    """Half-width of the matching window around each cued turn.

    ``rhythm-metrics-v2`` (owner decision 2026-10-12): +-min(1.25 s, 0.45 x the
    shortest spacing between consecutive cued turns, min(inhale + hold, exhale)).
    Below half that spacing, windows of consecutive turns never overlap, so a
    turn can never be credited to the wrong cue and matches never cross.
    ``rhythm-metrics-v1`` (logs before 2026-10-12, reported as a check):
    +-min(0.75 s, 0.35 x the shortest positive phase).
    """
    if metrics == METRICS_V1_ID:
        shortest = min(d for d in (inhale_s, hold_s, exhale_s) if d > 0)
        return min(0.75, 0.35 * shortest)
    if metrics != METRICS_ID:
        raise ValueError(f"unknown metrics version {metrics!r}")
    return min(1.25, 0.45 * min(inhale_s + hold_s, exhale_s))


@dataclass(frozen=True)
class TargetPlan:
    pattern: str
    inhale_s: float
    hold_s: float
    exhale_s: float
    cycles: int
    practice: bool = False   # practice patterns are evaluated but get no run summary


@dataclass(frozen=True)
class ClockSegment:
    """Target time ran from ``target_start_s`` at PC time ``host_start_s`` until ``host_end_s``."""

    host_start_s: float
    target_start_s: float
    host_end_s: float | None = None
    end_reason: str = ""          # pause / stage_end / finish / cancel ("" while running)


@dataclass(frozen=True)
class SourceSpan:
    source: Source
    host_start_s: float


@dataclass(frozen=True)
class RunEvidence:
    run_id: int
    plan: TargetPlan
    samples: tuple            # EvidenceSample, arrival order
    clock: tuple              # ClockSegment, chronological
    sources: tuple            # SourceSpan, chronological
    raw_increase_is_inhale: bool = False
    final_state: str = "COMPLETE"
    interruptions: int = 0
    wear_start_s: float | None = None   # PC time of the session's first belt sample (wear time)


@dataclass
class _Unit:
    segment: ClockSegment
    host_lo: float            # own PC range (no borrowing)
    host_hi: float
    ext_lo: float             # with borrowed evidence
    ext_hi: float

    def target_at(self, host_s: float) -> float:
        # rounded to 1 us so a sample on a cycle boundary is not moved by float error
        return round(self.segment.target_start_s + (host_s - self.segment.host_start_s), 6)

    @property
    def target_lo(self):
        return self.target_at(self.host_lo)

    @property
    def target_hi(self):
        return self.target_at(self.host_hi)

    def owns(self, host_s: float, extended: bool = True) -> bool:
        lo, hi = (self.ext_lo, self.ext_hi) if extended else (self.host_lo, self.host_hi)
        return lo <= host_s < hi


def signal_quality(samples) -> dict:
    """``{sample_id: "open_contact" | "spike"}`` for samples that are not breathing evidence."""
    flags, by_epoch = {}, {}
    for s in samples:
        if s.raw is None:
            continue
        if s.raw >= OPEN_CONTACT_RAW:
            flags[s.sample_id] = "open_contact"
        else:
            by_epoch.setdefault(s.epoch, []).append(s)
    for part in by_epoch.values():
        residuals = []
        for i, s in enumerate(part):
            neighbours = sorted(x.raw for x in part[max(0, i - 2):i + 3])
            residuals.append(s.raw - neighbours[len(neighbours) // 2])
        typical = statistics.median(abs(r) for r in residuals) if residuals else 0.0
        limit = max(SPIKE_MIN_ADC, SPIKE_MAD_FACTOR * typical)
        for s, r in zip(part, residuals):
            if abs(r) > limit:
                flags[s.sample_id] = "spike"
    return flags


def _offsets(samples) -> dict:
    offsets = {}
    for s in samples:
        if s.timing_valid:
            value = s.host_arrival_s - s.sample_time_s
            offsets[s.epoch] = min(value, offsets.get(s.epoch, value))
    return offsets


def _source_at(sources, host_s: float):
    current = None
    for span in sources:
        if span.host_start_s <= host_s:
            current = span.source
    return current


def _host_of(clock, target_s: float):
    """PC time at which the run clock last showed ``target_s`` (None if it never ran there)."""
    found = None
    for segment in clock:
        span = (segment.host_end_s - segment.host_start_s) if segment.host_end_s is not None else math.inf
        if segment.target_start_s <= target_s < segment.target_start_s + span:
            found = segment.host_start_s + (target_s - segment.target_start_s)
    return found


def _attempt_quality(evidence, offsets, quality, start: float, stop: float) -> dict:
    """Quality evidence of a cycle that no single unit covers (gap, reset, keys, pause inside it).

    Uses the last clock segment that ran the cycle's start; counts what arrived in the
    cycle's PC interval of that attempt, and whether keys drove any part of it.
    """
    segment = None
    for candidate in evidence.clock:
        span = (candidate.host_end_s - candidate.host_start_s) if candidate.host_end_s is not None else math.inf
        if candidate.target_start_s <= start < candidate.target_start_s + span:
            segment = candidate
    if segment is None:
        return {"keyboard": False}
    h0 = segment.host_start_s + (start - segment.target_start_s)
    h1 = segment.host_start_s + (stop - segment.target_start_s)
    if segment.host_end_s is not None:
        h1 = min(h1, segment.host_end_s)
    received, flagged, valid = 0, {"open_contact": 0, "spike": 0}, 0
    for s in evidence.samples:
        if s.epoch in offsets and h0 <= round(s.sample_time_s + offsets[s.epoch], 6) < h1:
            received += 1
            if s.sample_id in quality:
                flagged[quality[s.sample_id]] += 1
            elif s.continuous:
                valid += 1
    keyboard = (_source_at(evidence.sources, h0) == Source.KEYBOARD
                or any(h0 < span.host_start_s < h1 and span.source == Source.KEYBOARD for span in evidence.sources))
    row = {"keyboard": keyboard,
           "coverage": _r(min(1.0, valid * NOMINAL_PERIOD_S / (stop - start))),
           "missing_samples": max(0, round((stop - start) / NOMINAL_PERIOD_S) - received),
           "open_contact_samples": flagged["open_contact"], "spike_samples": flagged["spike"]}
    if evidence.wear_start_s is not None:
        row["wear_min"] = _r((h0 - evidence.wear_start_s) / 60.0)
        row["wear_over_limit"] = row["wear_min"] > WEAR_LIMIT_MIN
    return row


def _breaks(samples, offsets, sources) -> list[float]:
    """PC times at which evidence is cut: epoch changes, gaps, untimed packets, source changes."""
    cuts, previous = [], None
    for s in samples:
        if s.epoch not in offsets:
            continue
        host = s.sample_time_s + offsets[s.epoch] if s.timing_valid else s.host_arrival_s
        if previous is not None and (s.epoch != previous.epoch or s.gap_before > 0 or not s.timing_valid):
            cuts.append(host)
        previous = s
    cuts.extend(span.host_start_s for span in sources[1:])
    return sorted(cuts)


def _units(evidence: RunEvidence, offsets, window: float) -> list[_Unit]:
    last_host = max((s.host_arrival_s for s in evidence.samples), default=0.0)
    cuts = _breaks(evidence.samples, offsets, evidence.sources)
    units = []
    previous_end = ""
    for segment in evidence.clock:
        # a resumed segment never borrows evidence from before its start (the pause)
        may_borrow = previous_end != "pause"
        previous_end = segment.end_reason
        end = segment.host_end_s if segment.host_end_s is not None else last_host
        bounds = [segment.host_start_s] + [c for c in cuts if segment.host_start_s < c < end] + [end]
        for index, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            if hi <= lo or _source_at(evidence.sources, lo) != Source.SENSOR:
                continue
            ext_lo = lo - window if index == 0 and may_borrow else lo
            last = index == len(bounds) - 2
            ext_hi = hi + window if last and segment.end_reason in EXTENDABLE_ENDS else hi
            # borrowing never reaches across a cut
            ext_lo = max([ext_lo] + [c for c in cuts if c <= lo])
            ext_hi = min([ext_hi] + [c for c in cuts if c >= hi])
            units.append(_Unit(segment, lo, hi, ext_lo, ext_hi))
    return units


def _unit_observations(evidence: RunEvidence, unit: _Unit, offsets, quality, extended: bool = True) -> list:
    """IN / EX onsets of one evaluation unit, in target time: ``[(target_s, phase, event)]``.

    Events are extracted from this unit's own samples only, so no event's support
    crosses a pause, a reset, a gap or a keyboard span; open contact breaks the
    evidence (no support across it) and a spike sample is left out.
    """
    unit_samples = [replace(s, raw=None) if quality.get(s.sample_id) == "open_contact" else s
                    for s in evidence.samples
                    if s.epoch in offsets and unit.owns(s.sample_time_s + offsets[s.epoch])
                    and quality.get(s.sample_id) != "spike"]
    observed = []
    for event in extract_events(unit_samples, evidence.raw_increase_is_inhale):
        host = event.onset_s + offsets[event.epoch]
        if event.phase in (Phase.IN, Phase.EX) and unit.owns(host, extended):
            observed.append((unit.target_at(host), event.phase, event))
    return observed


def observed_onsets(evidence: RunEvidence) -> list[tuple[float, Phase]]:
    """Breath onsets the evaluator sees in the evidence so far, in run target time (for display).

    The same units, quality rules and extraction as ``evaluate``; each unit shows
    only onsets inside its own range (no borrowed evidence, so none twice).
    Nothing is shown for previews, pauses, keyboard spans or excluded samples.
    """
    if evidence.plan is None or not evidence.clock:
        return []
    plan = evidence.plan
    window = matching_window_s(plan.inhale_s, plan.hold_s, plan.exhale_s)
    quality = signal_quality(evidence.samples)
    offsets = _offsets(evidence.samples)
    marks = []
    for unit in _units(evidence, offsets, window):
        marks.extend((t, phase) for t, phase, _event in _unit_observations(evidence, unit, offsets, quality, False))
    return sorted(marks, key=lambda mark: mark[0])


def match_onsets(targets, observed, window: float) -> dict:
    """One-to-one matching of observed to target onsets of the same phase (7.2).

    ``targets`` and ``observed`` are lists of ``(time, phase)``.  Each target,
    in chronological order, takes the closest unused observation of its phase
    within ``window`` (ties: the earlier one).  The window is below half the
    spacing of consecutive cued turns (see :func:`matching_window_s`), so
    windows of neighbouring targets never overlap, matches cannot cross and
    this equals an order-preserving optimal matcher (A5).  Returns
    ``{target index: observed index}``.
    """
    used, pairs = set(), {}
    for i in sorted(range(len(targets)), key=lambda k: targets[k][0]):
        t_target, phase = targets[i]
        best = None
        for j, (t_obs, obs_phase) in enumerate(observed):
            if j in used or obs_phase != phase or abs(t_obs - t_target) > window:
                continue
            if best is None or (abs(t_obs - t_target), t_obs) < (abs(observed[best][0] - t_target), observed[best][0]):
                best = j
        if best is not None:
            used.add(best)
            pairs[i] = best
    return pairs


def _median(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    return round(statistics.median(values), 3) if values else None


def _r(value):
    return None if value is None else round(value, 3)


def evaluate(evidence: RunEvidence, metrics: str = METRICS_ID) -> dict:
    """Evaluate one run; ``metrics`` selects the matching window version (default: current)."""
    plan = evidence.plan
    timeline = target_timeline(plan.inhale_s, plan.hold_s, plan.exhale_s, plan.cycles)
    window = matching_window_s(plan.inhale_s, plan.hold_s, plan.exhale_s, metrics)
    quality = signal_quality(evidence.samples)
    offsets = _offsets(evidence.samples)
    units = _units(evidence, offsets, window)
    event_count = 0

    cycles = {}
    for segment in timeline:
        cycles.setdefault(segment.cycle, []).append(segment)

    def cycle_span(number):
        return cycles[number][0].start_s, cycles[number][-1].end_s

    # attempted cycles: their target interval ran at some point
    attempted = set()
    for segment in evidence.clock:
        end = segment.host_end_s
        target_end = segment.target_start_s + (end - segment.host_start_s) if end is not None else math.inf
        for number in cycles:
            start, stop = cycle_span(number)
            if start < target_end and stop > segment.target_start_s:
                attempted.add(number)

    results = {}  # cycle -> row (the last complete attempt wins)
    for unit in units:
        lo, hi = unit.target_lo, unit.target_hi
        covered = [n for n in cycles if cycle_span(n)[0] >= lo - 1e-6 and cycle_span(n)[1] <= hi + 1e-6]
        if not covered:
            continue
        observed = _unit_observations(evidence, unit, offsets, quality)
        event_count += len(observed)
        # valid samples per cycle (own range only)
        valid = {n: [] for n in covered}
        received = {n: 0 for n in covered}
        flagged = {n: {"open_contact": 0, "spike": 0} for n in covered}
        for s in evidence.samples:
            if s.epoch not in offsets:
                continue
            t = unit.target_at(s.sample_time_s + offsets[s.epoch])
            if not unit.target_lo <= t < unit.target_hi:  # own range, compared in rounded target time
                continue
            for n in covered:
                start, stop = cycle_span(n)
                if start <= t < stop:
                    received[n] += 1
                    if s.sample_id in quality:
                        flagged[n][quality[s.sample_id]] += 1
                    elif s.continuous:
                        valid[n].append((t, s.phase))
                    break
        # targets: IN and EX onsets of the covered cycles, chronological
        targets = sorted((seg.start_s, seg.phase, seg.cycle) for n in covered for seg in cycles[n]
                         if seg.phase in (TargetPhase.IN, TargetPhase.EX))
        if plan.cycles in covered:
            # the inhale that would start the next cycle ends the last one: it is matched
            # (for the last exhale's duration and period) but never counted as missing or extra
            targets.append((cycle_span(plan.cycles)[1], TargetPhase.IN, plan.cycles + 1))
        pairs = match_onsets([(t, Phase.IN if ph == TargetPhase.IN else Phase.EX) for t, ph, _n in targets],
                             [(t, ph) for t, ph, _e in observed], window)
        used = set(pairs.values())
        matched = {(targets[i][2], targets[i][1]): (observed[j][0], observed[j][2]) for i, j in pairs.items()}
        for number in covered:
            start, stop = cycle_span(number)
            seg = {s.phase: s for s in cycles[number]}
            coverage = min(1.0, len(valid[number]) * NOMINAL_PERIOD_S / (stop - start))
            row = {"cycle": number, "coverage": _r(coverage),
                   "missing_samples": max(0, round((stop - start) / NOMINAL_PERIOD_S) - received[number]),
                   "open_contact_samples": flagged[number]["open_contact"],
                   "spike_samples": flagged[number]["spike"]}
            if evidence.wear_start_s is not None:
                wear = (unit.segment.host_start_s + start - unit.segment.target_start_s
                        - evidence.wear_start_s) / 60.0
                row["wear_min"] = _r(wear)
                row["wear_over_limit"] = wear > WEAR_LIMIT_MIN
            if coverage < MIN_CYCLE_COVERAGE:
                row["status"] = "insufficient_data"
                results[number] = row
                continue
            row["status"] = "evaluated"
            in_obs = matched.get((number, TargetPhase.IN))
            ex_obs = matched.get((number, TargetPhase.EX))
            nxt = (matched.get((number + 1, TargetPhase.IN))
                   if number + 1 in covered or number == plan.cycles else None)
            row["in_onset_error_s"] = _r(in_obs[0] - seg[TargetPhase.IN].start_s) if in_obs else None
            row["ex_onset_error_s"] = _r(ex_obs[0] - seg[TargetPhase.EX].start_s) if ex_obs else None
            row["in_confirm_delay_s"] = _r(in_obs[1].confirmed_s - in_obs[1].onset_s) if in_obs else None
            row["ex_confirm_delay_s"] = _r(ex_obs[1].confirmed_s - ex_obs[1].onset_s) if ex_obs else None
            row["in_to_ex_target_s"] = plan.inhale_s + plan.hold_s
            row["in_to_ex_s"] = _r(ex_obs[0] - in_obs[0]) if in_obs and ex_obs else None
            row["ex_to_in_target_s"] = plan.exhale_s
            row["ex_to_in_s"] = _r(nxt[0] - ex_obs[0]) if ex_obs and nxt else None
            row["period_error_s"] = (_r(nxt[0] - in_obs[0] - (stop - start)) if in_obs and nxt else None)
            row["missing"] = (in_obs is None) + (ex_obs is None)
            row["extra"] = sum(1 for index, (t, _p, _e) in enumerate(observed)
                               if index not in used and start <= t < stop)
            row["matched"] = 2 - row["missing"]
            if TargetPhase.HOLD in seg:
                hold = seg[TargetPhase.HOLD]
                in_hold = [p for t, p in valid[number] if hold.start_s <= t < hold.end_s]
                row["neutral_proxy_s"] = _r(sum(p == Phase.NEUTRAL for p in in_hold) * NOMINAL_PERIOD_S)
            row["censored"] = unit.ext_hi < unit.segment.host_start_s + (stop + window - unit.segment.target_start_s)
            results[number] = row

    cancelled = evidence.final_state == "CANCELLED"
    rows = []
    for number in sorted(cycles):
        if number in results:
            rows.append(results[number])
        elif number in attempted:
            row = _attempt_quality(evidence, offsets, quality, *cycle_span(number))
            status = ("cancelled" if cancelled else "keyboard" if row.pop("keyboard") else "insufficient_data")
            rows.append({"cycle": number, "status": status, **row})
        elif cancelled:
            rows.append({"cycle": number, "status": "cancelled"})
    evaluated = [row for row in rows if row["status"] == "evaluated"]
    attempted_rows = [row for row in rows if row["cycle"] in attempted]
    coverage_values = [row.get("coverage") or 0.0 for row in attempted_rows if row["status"] != "keyboard"]
    run_coverage = _r(sum(coverage_values) / len(coverage_values)) if coverage_values else 0.0
    expected = 2 * len(evaluated)
    matched = sum(row["matched"] for row in evaluated)
    summary_ok = (len(evaluated) >= MIN_RUN_CYCLES and run_coverage >= MIN_RUN_COVERAGE)
    errors_in = [row["in_onset_error_s"] for row in evaluated]
    errors_ex = [row["ex_onset_error_s"] for row in evaluated]
    summary = {
        "status": ("practice" if plan.practice else "ok") if summary_ok else "insufficient_data",
        "cycles_planned": plan.cycles,
        "cycles_attempted": len(attempted),
        "cycles_evaluated": len(evaluated),
        "cycles_insufficient": sum(row["status"] == "insufficient_data" for row in rows),
        "cycles_cancelled": sum(row["status"] == "cancelled" for row in rows),
        "cycles_keyboard": sum(row["status"] == "keyboard" for row in rows),
        "cycles_censored": sum(bool(row.get("censored")) for row in evaluated),
        "interruptions": evidence.interruptions,
        "valid_coverage": run_coverage,
        "transitions_expected": expected,
        "transitions_matched": matched,
        "transitions_missing": sum(row["missing"] for row in evaluated),
        "transitions_extra": sum(row["extra"] for row in evaluated),
        "in_onset_error_median_s": _median(errors_in),
        "ex_onset_error_median_s": _median(errors_ex),
        "onset_abs_error_median_s": _median([abs(e) for e in errors_in + errors_ex if e is not None]),
        "in_to_ex_median_s": _median([row["in_to_ex_s"] for row in evaluated]),
        "ex_to_in_median_s": _median([row["ex_to_in_s"] for row in evaluated]),
        "period_error_median_s": _median([row["period_error_s"] for row in evaluated]),
        "neutral_proxy_median_s": _median([row.get("neutral_proxy_s") for row in evaluated]),
        "missing_samples": sum(row.get("missing_samples", 0) for row in rows),
        "open_contact_samples": sum(row.get("open_contact_samples", 0) for row in rows),
        "spike_samples": sum(row.get("spike_samples", 0) for row in rows),
        "cycles_over_wear_limit": sum(bool(row.get("wear_over_limit")) for row in rows),
    }
    return {
        "pipeline": {**PIPELINE_IDS, "metrics": metrics},
        "run_id": evidence.run_id,
        "pattern": plan.pattern,
        "target": {"inhale_s": plan.inhale_s, "hold_s": plan.hold_s, "exhale_s": plan.exhale_s,
                   "cycles": plan.cycles, "practice": plan.practice},
        "matching_window_s": round(window, 3),
        "timing_basis": "device",
        "final_state": evidence.final_state,
        "input_sources": sorted({span.source.value for span in evidence.sources}),
        "summary": summary,
        "cycles": rows,
        "events": event_count,
    }
