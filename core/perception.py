"""Breath events from the frozen detector's output (plan 7.1, ``breath-events-v1``).

The frozen detector (``pc-stable-v1``) confirms a phase change about 0.8 s
after the belt turned.  An event's *onset* is taken from the signal itself,
looking back over the samples since the previous IN/EX onset (the support):

* ``support-extreme`` - a direct IN <-> EX turn: the turning point (extreme)
  of the raw signal after a 3-sample centred mean.
* ``support-departure`` - a change out of a neutral (hold) span: the later of
  the turning point and the last sample still at the hold's level before the
  signal leaves it.  On a flat, noisy hold the extreme lies anywhere on the
  plateau (the departure is later and right); on a slowly drifting tail the
  level band is left too early (the extreme is later and right).

The confirmation time is kept too.  The offline turning-point reference
(``tools/analysis/reference.py``) is the validation yardstick (M3).

Only continuous evidence is used: a new device epoch, a gap, a packet without
device time or a detector without output ends the current evidence run, so no
event spans a gap (rule 6).  Targets are never read here (rule 4, A20).
"""

from __future__ import annotations

from dataclasses import dataclass

from core.contracts import BreathEvent, Phase, Validity

ONSET_METHOD = "support-extreme"
DEPARTURE_METHOD = "support-departure"
SMOOTH_HALF_S = 0.15       # 3-sample centred mean at 10 Hz (bias on a flat plateau <= one sample)
MAX_LOOKBACK_S = 12.0      # longest phase searched for a turning point
HOLD_BAND_FRACTION = 0.02  # hold level band: 2 % of the support's range ...
HOLD_BAND_NOISE = 3.0      # ... or 3 x the hold's sample-to-sample noise (MAD), whichever is larger

_DETECTOR_PHASE = {"IN": Phase.IN, "EX": Phase.EX, "HOLD": Phase.NEUTRAL, "NEUTRAL": Phase.NEUTRAL}


def detector_phase(value) -> Phase:
    """Map a logged/stable detector phase (name or game code) to an observed Phase."""
    if value in (None, ""):
        return Phase.UNKNOWN
    if isinstance(value, int) or (isinstance(value, str) and value.lstrip("-").isdigit()):
        return {1: Phase.IN, 0: Phase.EX, 2: Phase.NEUTRAL}.get(int(value), Phase.UNKNOWN)
    return _DETECTOR_PHASE.get(str(value).upper().replace("INHALE", "IN").replace("EXHALE", "EX"),
                               Phase.UNKNOWN)


@dataclass(frozen=True)
class EvidenceSample:
    """One belt sample as the evaluator sees it (live and in replay)."""

    sample_id: int
    epoch: int
    sample_time_s: float          # belt time within the epoch
    host_arrival_s: float         # PC monotonic arrival time
    raw: float | None
    phase: Phase                  # frozen detector output; UNKNOWN when it has none
    timing_valid: bool = True
    gap_before: int = 0

    @property
    def continuous(self) -> bool:
        return self.timing_valid and self.raw is not None and self.phase != Phase.UNKNOWN


def _smooth(times, values, half_s=SMOOTH_HALF_S):
    out, lo, hi, total = [], 0, 0, 0.0
    for t in times:
        while hi < len(values) and times[hi] <= t + half_s + 1e-9:
            total += values[hi]
            hi += 1
        while times[lo] < t - half_s - 1e-9:
            total -= values[lo]
            lo += 1
        out.append(total / (hi - lo))
    return out


def _median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def support_departure(samples, start_s: float, hold_from_s: float) -> tuple[float, int, int] | None:
    """End of a hold plateau: the last sample within the hold's level band (time, first id, last id)."""
    window = [s for s in samples if s.sample_time_s > start_s]
    hold = [i for i, s in enumerate(window) if s.sample_time_s >= hold_from_s]
    if len(window) < 3 or len(hold) < 3:
        return None
    times = [s.sample_time_s for s in window]
    smooth = _smooth(times, [s.raw for s in window])
    level = _median([smooth[i] for i in hold])
    steps = [abs(window[i].raw - window[i - 1].raw) for i in hold[1:]]
    band = max(HOLD_BAND_FRACTION * (max(smooth) - min(smooth)), HOLD_BAND_NOISE * _median(steps))
    inside = [i for i in hold if abs(smooth[i] - level) <= band]
    if not inside:
        return None
    return times[inside[-1]], window[0].sample_id, window[-1].sample_id


def support_extreme(samples, start_s: float, rising: bool) -> tuple[float, int, int] | None:
    """Turning point of the smoothed raw signal after ``start_s``: (time, first id, last id).

    ``rising``: the new phase raises raw, so its onset is the minimum (else the maximum).
    """
    window = [s for s in samples if s.sample_time_s > start_s]
    if len(window) < 2:
        return None
    times = [s.sample_time_s for s in window]
    smooth = _smooth(times, [s.raw for s in window])
    target = min(smooth) if rising else max(smooth)
    index = max(i for i, value in enumerate(smooth) if value == target)  # last sample at the extreme
    # the 3-sample mean can pull an asymmetric turn one sample early: take the raw
    # extreme among the smoothed extreme and its neighbours
    near = range(max(0, index - 1), min(len(window), index + 2))
    # lowest (rising) / highest raw; on a tie the later sample (where the plateau ends)
    index = min(near, key=lambda i: (window[i].raw if rising else -window[i].raw, -i))
    return times[index], window[0].sample_id, window[-1].sample_id


class EventExtractor:
    """Turns a sample stream into breath events; deterministic in the samples alone."""

    def __init__(self, raw_increase_is_inhale: bool = False):
        self.raw_increase_is_inhale = raw_increase_is_inhale
        self.events: list[BreathEvent] = []
        self._run: list[EvidenceSample] = []   # current continuous evidence
        self._phase = Phase.UNKNOWN
        self._last_onset_s = None
        self._neutral_from_s = None   # first sample of the current neutral span

    def _break(self):
        self._run, self._phase, self._last_onset_s, self._neutral_from_s = [], Phase.UNKNOWN, None, None

    def push(self, sample: EvidenceSample) -> BreathEvent | None:
        if self._run and (sample.epoch != self._run[-1].epoch or sample.gap_before > 0):
            self._break()
        if not sample.continuous:
            self._break()
            return None
        self._run.append(sample)
        horizon = sample.sample_time_s - MAX_LOOKBACK_S
        while self._run and self._run[0].sample_time_s < horizon:
            self._run.pop(0)
        previous, self._phase = self._phase, sample.phase
        if sample.phase == Phase.NEUTRAL and previous != Phase.NEUTRAL:
            self._neutral_from_s = sample.sample_time_s
        if previous in (Phase.UNKNOWN, sample.phase) or sample.phase == Phase.NEUTRAL:
            return None  # not a transition into IN / EX
        start = self._last_onset_s if self._last_onset_s is not None else self._run[0].sample_time_s - 1.0
        if previous == Phase.NEUTRAL:
            if self._neutral_from_s is None:
                return None  # no observed hold start: no supported onset
            rising = (sample.phase == Phase.IN) == self.raw_increase_is_inhale
            extreme = support_extreme(self._run, start, rising)
            departure = support_departure(self._run, start, self._neutral_from_s)
            if departure is not None and (extreme is None or departure[0] > extreme[0]):
                method, found = DEPARTURE_METHOD, departure
            else:
                method, found = ONSET_METHOD, extreme
        else:
            rising = (sample.phase == Phase.IN) == self.raw_increase_is_inhale
            method, found = ONSET_METHOD, support_extreme(self._run, start, rising)
        if found is None:
            return None
        onset, first_id, last_id = found
        if self._last_onset_s is None and onset <= self._run[0].sample_time_s:
            # the extreme is the first sample of the evidence: the turn happened before
            # it (in a gap, a pause, open contact or before the run), so it is not seen
            return None
        self._last_onset_s = onset
        event = BreathEvent(sample.phase, previous, onset_s=onset, confirmed_s=sample.sample_time_s,
                            onset_method=method, epoch=sample.epoch,
                            support_first_id=first_id, support_last_id=last_id, validity=Validity.VALID)
        self.events.append(event)
        return event


def extract_events(samples, raw_increase_is_inhale: bool = False) -> list[BreathEvent]:
    extractor = EventExtractor(raw_increase_is_inhale)
    for sample in samples:
        extractor.push(sample)
    return extractor.events
