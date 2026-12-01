"""Finite, cue-authored Challenge routes independent of signal thresholds."""

from dataclasses import dataclass
import math
from typing import Sequence


# Route height for fullness f (0 = breathed out, 1 = breathed in), as a
# fraction of the play field from the top.  The rhythm presets' default depth
# (0.25-0.75) reproduces the original 0.5 +- 0.18 route exactly.
ROUTE_EMPTY_Y = 0.86
ROUTE_FULL_Y = 0.14
DEFAULT_LOW = 0.25
DEFAULT_HIGH = 0.75


def fullness_to_y(fullness: float) -> float:
    return ROUTE_EMPTY_Y + (ROUTE_FULL_Y - ROUTE_EMPTY_Y) * fullness


@dataclass(frozen=True)
class CueWindow:
    phase: int
    starts_at_s: float
    duration_s: float


@dataclass(frozen=True)
class CueSchedule:
    """A user-selected or calibration-suggested comfortable cue cadence.

    Rhythm presets (``cycles == 0``) repeat for the selected session length.
    Breathing techniques run a fixed number of cycles and may hold after the
    inhale.  ``low`` / ``high`` are the route's fullness when breathed out / in
    (0 = empty, 1 = full); every pattern uses the same comfortable range
    (owner decision 2026-10-11: depth is never evaluated, and full-depth routes
    invited over-breathing).  Unscored techniques are practice only.
    """

    key: str
    label: str
    inhale_s: float
    hold_s: float
    exhale_s: float
    source: str = "preset"
    slow_opt_in: bool = False
    cycles: int = 0
    low: float = DEFAULT_LOW
    high: float = DEFAULT_HIGH
    scored: bool = True
    ramp: str = "smooth"

    @property
    def period_s(self) -> float:
        return self.inhale_s + self.hold_s + self.exhale_s

    @property
    def breaths_per_minute(self) -> float:
        return 60.0 / self.period_s

    @property
    def is_technique(self) -> bool:
        return self.cycles > 0

    @property
    def total_s(self) -> float:
        return self.cycles * self.period_s


NATURAL_SCHEDULE = CueSchedule("natural", "Natural · 2 in / 2 out", 2.0, 0.0, 2.0)
GENTLE_SCHEDULE = CueSchedule("gentle", "Gentle · 3 in / 3 out", 3.0, 0.0, 3.0)
SLOW_SCHEDULE = CueSchedule("slow", "Slow opt-in · 4 in / 6 out", 4.0, 0.0, 6.0, slow_opt_in=True)
# Breathing techniques (adapted from the team's Breath Journey prototype).
ABDOMINAL_SCHEDULE = CueSchedule("abdominal", "Abdominal · 4 in / 2 hold / 6 out", 4.0, 2.0, 6.0,
                                 cycles=8, ramp="flow")
DEEP_SCHEDULE = CueSchedule("deep", "Deep · 5 in / 2 hold / 7 out", 5.0, 2.0, 7.0,
                            cycles=7, ramp="flow")
RETENTION_SCHEDULE = CueSchedule("retention", "Retention · 4 in / 4 hold / 6 out", 4.0, 4.0, 6.0,
                                 cycles=7, ramp="flow")
RAPID_SCHEDULE = CueSchedule("rapid", "Rapid practice · 1.5 in / 1.5 out", 1.5, 0.0, 1.5,
                             cycles=20, scored=False, ramp="flow")
SCHEDULE_PRESETS = (NATURAL_SCHEDULE, GENTLE_SCHEDULE, SLOW_SCHEDULE,
                    ABDOMINAL_SCHEDULE, DEEP_SCHEDULE, RETENTION_SCHEDULE, RAPID_SCHEDULE)
# Order of the Challenge pattern list.  Natural (2/2) was removed from the list
# (owner decision 2026-10-11); it and Slow stay available from --cue-profile.
MENU_SCHEDULES = (ABDOMINAL_SCHEDULE, DEEP_SCHEDULE, RETENTION_SCHEDULE, RAPID_SCHEDULE,
                  GENTLE_SCHEDULE)
SCHEDULE_DESCRIPTIONS = {
    "abdominal": "Slow belly breathing with a short pause at the top. Scored on when each breath starts and how long it lasts.",
    "deep": "Long, slow breaths with a 2 s pause at the top. Scored on when each breath starts and how long it lasts.",
    "retention": "Breathe in, hold for 4 s, then breathe out slowly. Scored on when each breath starts and how long it lasts.",
    "rapid": "Quick, shallow breaths at 20 per minute. Practice only: timing shown, not scored.",
    "natural": "Easy everyday rhythm, 2 s in and 2 s out. Scored on when each breath starts and how long it lasts.",
    "gentle": "Calm rhythm, 3 s in and 3 s out. Scored on when each breath starts and how long it lasts.",
    "slow": "Slow rhythm, 4 s in and 6 s out (opt-in). Scored on when each breath starts and how long it lasts.",
}


def split_cycles(cycles: int, stages: int) -> list[int]:
    """Whole cycles per stage, earlier stages first (8 over 3 -> 3, 3, 2)."""

    base, extra = divmod(int(cycles), int(stages))
    return [base + (1 if index < extra else 0) for index in range(stages)]


def schedule_from_calibration(label: str, inhale_s: float, hold_s: float, exhale_s: float) -> CueSchedule:
    """Accept a signal/calibration recommendation without deriving it here."""

    if inhale_s <= 0 or exhale_s <= 0 or hold_s < 0:
        raise ValueError("calibration cadence requires positive IN/EX and non-negative HOLD")
    # A legacy calibration may contain a neutral duration.  Participant-facing
    # routes intentionally omit it: neutral is an abstention, not a HOLD target.
    return CueSchedule("calibration", label, inhale_s, 0.0, exhale_s, source="calibration")


@dataclass(frozen=True)
class PathPoint:
    time_s: float
    center_y: float
    clearance_px: float


@dataclass(frozen=True)
class Gate:
    """A passable opening centered on the authored route."""

    time_s: float
    center_y: float
    half_opening: float


def build_cue_timeline(inhale_s: float, hold_s: float, exhale_s: float, cycles: int) -> list[CueWindow]:
    """Create a finite target timeline without changing the requested cadence."""

    if inhale_s <= 0 or exhale_s <= 0 or hold_s < 0 or cycles <= 0:
        raise ValueError("IN/EX and cycles must be positive; HOLD may be zero")
    cues: list[CueWindow] = []
    cursor = 0.0
    for _ in range(cycles):
        for phase, duration in ((1, inhale_s), (2, hold_s), (0, exhale_s)):
            if duration == 0:
                continue
            cues.append(CueWindow(phase, cursor, duration))
            cursor += duration
    return cues


def build_timeline_for_duration(schedule: CueSchedule, duration_s: float) -> list[CueWindow]:
    """Repeat any supplied schedule and trim the last cue at the finite endpoint."""

    if duration_s <= 0:
        raise ValueError("session duration must be positive")
    cues: list[CueWindow] = []
    cursor = 0.0
    phases = ((1, schedule.inhale_s), (2, schedule.hold_s), (0, schedule.exhale_s))
    while cursor < duration_s - 1e-9:
        for phase, requested in phases:
            if requested <= 0 or cursor >= duration_s - 1e-9:
                continue
            actual = min(requested, duration_s - cursor)
            cues.append(CueWindow(phase, cursor, actual))
            cursor += actual
    return cues


def timeline_duration(cues: Sequence[CueWindow]) -> float:
    return max((cue.starts_at_s + cue.duration_s for cue in cues), default=0.0)


def cue_phase_at(cues: Sequence[CueWindow], time_s: float) -> int:
    if not cues:
        return 2
    bounded = max(0.0, min(time_s, timeline_duration(cues) - 1e-6))
    for cue in cues:
        if cue.starts_at_s <= bounded < cue.starts_at_s + cue.duration_s:
            return cue.phase
    return cues[-1].phase


def _smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def _flow_ramp(value: float) -> float:
    """Mostly constant flow with rounded ends.

    A smoothstep asks the user to be almost still around every phase change,
    which a slope detector reads as neutral; techniques use this instead.
    """
    value = max(0.0, min(1.0, value))
    return 0.6 * value + 0.4 * (0.5 - 0.5 * math.cos(math.pi * value))


def route_center_at(cues: Sequence[CueWindow], time_s: float, amplitude: float = 0.18,
                    *, low: float | None = None, high: float | None = None,
                    ramp: str = "smooth") -> float:
    """Return an eased normalized centerline authored from the cue timeline.

    Without ``low`` / ``high`` the route spans 0.5 +- ``amplitude``; with them
    it spans the technique's target depth (see :func:`fullness_to_y`).  HOLD
    keeps the breathed-in height.
    """

    if not cues:
        return 0.5
    cue = next(
        (item for item in cues if item.starts_at_s <= time_s < item.starts_at_s + item.duration_s),
        cues[-1],
    )
    progress = (time_s - cue.starts_at_s) / max(cue.duration_s, 1e-6)
    if low is None or high is None:
        top, bottom = 0.5 - amplitude, 0.5 + amplitude
    else:
        top, bottom = fullness_to_y(high), fullness_to_y(low)
    shape = _flow_ramp if ramp == "flow" else _smoothstep
    if cue.phase == 1:
        return bottom + (top - bottom) * shape(progress)
    if cue.phase == 0:
        return top + (bottom - top) * shape(progress)
    return top


def route_shape(schedule: "CueSchedule") -> dict:
    """Keyword arguments that draw ``schedule``'s route."""

    return {"low": schedule.low, "high": schedule.high, "ramp": schedule.ramp}


def build_reachable_path(cues: Sequence[CueWindow], corridor_half_width: float, sample_s: float = 0.20,
                         **shape) -> list[PathPoint]:
    """Sample the cue-authored centerline in normalized playfield coordinates."""

    if not 0.05 <= corridor_half_width <= 0.40:
        raise ValueError("corridor half-width must be a normalized playfield fraction")
    duration = timeline_duration(cues)
    count = math.ceil(duration / sample_s)
    return [
        PathPoint(min(index * sample_s, duration),
                  route_center_at(cues, min(index * sample_s, duration), **shape), corridor_half_width)
        for index in range(count + 1)
    ]


def build_gates(cues: Sequence[CueWindow], corridor_half_width: float, interval_s: float,
                **shape) -> list[Gate]:
    """Place deterministic gates whose openings fully contain the route corridor."""

    duration = timeline_duration(cues)
    gates = []
    cursor = max(4.0, interval_s)
    while cursor < duration - 2.0:
        gates.append(Gate(cursor, route_center_at(cues, cursor, **shape), corridor_half_width + 0.045))
        cursor += interval_s
    return gates


def gate_segments(gate: Gate, min_y: float = 0.0, max_y: float = 1.0):
    """Return obstacle spans outside the reachable opening."""

    opening_top = max(min_y, gate.center_y - gate.half_opening)
    opening_bottom = min(max_y, gate.center_y + gate.half_opening)
    return (min_y, opening_top), (opening_bottom, max_y)


def path_center_at(path: Sequence[PathPoint], time_s: float) -> float:
    if not path:
        return 0.5
    if time_s <= path[0].time_s:
        return path[0].center_y
    for left, right in zip(path, path[1:]):
        if left.time_s <= time_s <= right.time_s:
            amount = (time_s - left.time_s) / max(right.time_s - left.time_s, 1e-6)
            return left.center_y + (right.center_y - left.center_y) * amount
    return path[-1].center_y


# ---------------------------------------------------------------------------
# Breathing-technique routes
#
# The belt follows breath timing well but not breath size (see
# tools/archive/depth_calibration_check.py), so every pattern is evaluated on
# timing only (core/rhythm.py).  Depth is visual: the character's movement is
# stretched to each technique's route, so a normal breath fills any route.
# ---------------------------------------------------------------------------

BASE_ROUTE_HALF = 0.18   # half height of the rhythm presets' route
BASE_CONTROL_GAIN = 0.40  # AmplitudeControl gain used with that route
CHARACTER_LAG_S = 0.6     # median belt-turn -> visible character turn (L_char)


def route_time_at_character(active_time_s: float, delay_s: float = CHARACTER_LAG_S) -> float:
    """Target time of the route drawn at the character (owner decision 2026-10-12).

    The character shows a breath about CHARACTER_LAG_S after it happens, so the
    route is drawn that much later: a breath that turns exactly on the cue puts
    the character exactly on the route's bend.  Drawing the route on cue time
    asked players to breathe ~0.6 s early (dry run: -0.70 s in biofeedback).
    Display only: the cue, the evaluation and the log keep cue time.  ``delay_s``
    (main.py ``--route-delay``) tries other delays; a smaller one moves the route earlier.
    """
    return max(0.0, active_time_s - delay_s)


@dataclass(frozen=True)
class Difficulty:
    """Route width only: the route is decoration, the evaluation is the same at every difficulty."""

    key: str
    name: str
    corridor_scale: float  # multiplies the stage's route corridor half width


EASY = Difficulty("easy", "Easy", 1.15)
NORMAL = Difficulty("normal", "Normal", 1.00)
HARD = Difficulty("hard", "Hard", 0.85)
DIFFICULTIES = (EASY, NORMAL, HARD)


def route_half(schedule: CueSchedule) -> float:
    if not schedule.is_technique:
        return BASE_ROUTE_HALF
    return (fullness_to_y(schedule.low) - fullness_to_y(schedule.high)) / 2.0


def control_mapping(schedule: CueSchedule, base_gain: float = BASE_CONTROL_GAIN) -> tuple[float, float]:
    """(centre, gain) of the character height for ``schedule``'s route."""
    if not schedule.is_technique:
        return 0.5, base_gain
    centre = (fullness_to_y(schedule.low) + fullness_to_y(schedule.high)) / 2.0
    return centre, base_gain * route_half(schedule) / BASE_ROUTE_HALF


CORRIDOR_BREATH_FRACTION = 0.30  # Normal, stage 1: corridor half width per breath height


def technique_corridor(stage_half_width: float, schedule: CueSchedule, difficulty: Difficulty) -> float:
    """Drawn route corridor half width as a share of the technique's breath height.

    Stages narrow it as for the rhythm presets (0.20 / 0.17 / 0.14 relative to
    0.20); about +-30 % of a breath matches the breath-to-breath size variation
    the belt shows.  Decoration only.
    """
    breath = 2.0 * route_half(schedule)
    scaled = breath * CORRIDOR_BREATH_FRACTION * (stage_half_width / 0.20) * difficulty.corridor_scale
    return max(0.05, min(0.30, scaled))


