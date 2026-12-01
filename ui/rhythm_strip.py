"""Cue and observed breath, shown separately (plan M4).

A two-lane strip on run target time: the upper lane is the cue (the target
timeline), the lower lane marks where the belt showed a breath turning.  It
shows no numbers: timing numbers come only from the evaluator, on the results
screen.  Positions are fractions of the strip width, so the strip is the same
at every window size.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.contracts import Phase, TargetPhase

PAST_S = 6.0   # history shown left of "now"
AHEAD_S = 3.0  # cue shown ahead of "now"


@dataclass(frozen=True)
class StripView:
    bands: tuple[tuple[float, float, TargetPhase], ...]  # cue lane: (x0, x1, phase), fractions
    marks: tuple[tuple[float, Phase], ...]                # breath lane: (x, phase of the turn into)
    now_x: float


def strip_view(timeline, observed_onsets, now_s: float, past_s: float = PAST_S, ahead_s: float = AHEAD_S) -> StripView:
    lo, span = now_s - past_s, past_s + ahead_s

    def x(t):
        return (t - lo) / span

    bands = tuple((max(0.0, x(s.start_s)), min(1.0, x(s.end_s)), s.phase)
                  for s in timeline if s.end_s > lo and s.start_s < lo + span)
    marks = tuple((x(t), phase) for t, phase in observed_onsets if lo <= t <= now_s)
    return StripView(bands, marks, x(now_s))
