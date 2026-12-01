"""The run's one target timeline (plan Section 8): segments, cycles, stage slices."""

from __future__ import annotations

from core.contracts import TargetPhase, TargetSegment

_TARGET_OF_CUE = {1: TargetPhase.IN, 2: TargetPhase.HOLD, 0: TargetPhase.EX}
_CUE_OF_TARGET = {value: key for key, value in _TARGET_OF_CUE.items()}


def run_cycles(period_s: float, session_duration_s: float, minimum: int = 1) -> int:
    """Whole cycles of a duration-based pattern (the run never ends mid-cycle)."""
    return max(minimum, round(session_duration_s / period_s))


def target_timeline(inhale_s: float, hold_s: float, exhale_s: float, cycles: int) -> tuple[TargetSegment, ...]:
    """The run's one target timeline: run target time, 1-based continuous cycle numbers."""
    if inhale_s <= 0 or exhale_s <= 0 or hold_s < 0 or cycles <= 0:
        raise ValueError("IN/EX and cycles must be positive; HOLD may be zero")
    segments, cursor = [], 0.0
    for cycle in range(1, cycles + 1):
        for phase, duration in ((TargetPhase.IN, inhale_s), (TargetPhase.HOLD, hold_s), (TargetPhase.EX, exhale_s)):
            if duration > 0:
                segments.append(TargetSegment(phase, cursor, cursor + duration, cycle))
                cursor += duration
    return tuple(segments)


def cycle_start_s(timeline, cycle: int) -> float:
    return next(segment.start_s for segment in timeline if segment.cycle == cycle)


def cycle_at(timeline, target_s: float) -> int:
    """Cycle running at run target time ``target_s`` (the last cycle at or after the end)."""
    for segment in timeline:
        if segment.start_s <= target_s < segment.end_s:
            return segment.cycle
    return timeline[-1].cycle if target_s >= timeline[-1].end_s else timeline[0].cycle


def stage_slice(timeline, first_cycle: int, cycles: int):
    """Segments of cycles ``first_cycle .. first_cycle + cycles - 1`` in stage-local time.

    Returns ``(stage_start_s, [(cue_phase, starts_at_s, duration_s), ...])``.
    """
    chosen = [segment for segment in timeline if first_cycle <= segment.cycle < first_cycle + cycles]
    start = chosen[0].start_s
    return start, [(_CUE_OF_TARGET[s.phase], s.start_s - start, s.duration_s) for s in chosen]
