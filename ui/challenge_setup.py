"""Challenge set-up: chosen pattern and its adjustable settings.

The pattern list picks a breathing pattern; its settings page adjusts what
suits that pattern:

* length: number of cycles for a breathing technique (whole breaths, at least
  three: a run summary needs three evaluated cycles), session minutes for a rhythm preset;
* difficulty: scored techniques only (Rapid practice is unscored); route width only;
* the study condition: the game with the character following the breath
  (biofeedback), the game with the character following the cue (pacer), or
  the cue alone without the game (cue only).  The belt is recorded and
  evaluated the same way in all three.

Settings are remembered per pattern for cycles; difficulty, rhythm length and
the condition apply to every pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .challenge_path import DIFFICULTIES, CueSchedule

# (minimum, maximum, step); at least 3 cycles: a run summary needs three evaluated cycles.
CYCLE_RANGES = {"rapid": (10, 90, 10)}
DEFAULT_CYCLE_RANGE = (3, 20, 1)
RHYTHM_DURATIONS_S = (60, 120, 180, 300, 600)
# Study conditions, logged as "condition" in MODE_START and RESULT_SUMMARY.
CONDITIONS = ("biofeedback", "pacer", "cue_only")
CONDITION_COPY = {
    "biofeedback": ("Game · character follows your breath", "biofeedback"),
    "pacer": ("Game · character follows the cue", "pacer, timing hidden"),
    "cue_only": ("Cue only · no game", "belt only, timing hidden"),
}


def cycle_range(schedule: CueSchedule) -> tuple[int, int, int]:
    return CYCLE_RANGES.get(schedule.key, DEFAULT_CYCLE_RANGE)


def minutes_label(seconds: float) -> str:
    total = round(seconds)
    return f"{total // 60}:{total % 60:02d}"


@dataclass
class ChallengeSetup:
    schedules: list
    index: int = 0
    duration_s: float = 180.0
    difficulty_index: int = 1  # Normal
    condition: str = "biofeedback"  # one of CONDITIONS
    cycles: dict = field(default_factory=dict)  # schedule key -> chosen cycles
    row: int = 0

    # ---------------- chosen pattern ----------------
    def schedule_at(self, index: int) -> CueSchedule:
        """The pattern at ``index`` with its chosen number of cycles."""
        schedule = self.schedules[index]
        if schedule.is_technique and schedule.key in self.cycles:
            return replace(schedule, cycles=self.cycles[schedule.key])
        return schedule

    @property
    def schedule(self) -> CueSchedule:
        return self.schedule_at(self.index)

    @property
    def pacer(self) -> bool:
        return self.condition == "pacer"

    @property
    def cue_only(self) -> bool:
        return self.condition == "cue_only"

    @property
    def difficulty(self):
        return DIFFICULTIES[self.difficulty_index]

    def options(self):
        """(schedule, session length in seconds, difficulty) for ChallengeOptions."""
        return self.schedule, self.duration_s, self.difficulty

    def move_pattern(self, step: int) -> None:
        self.index = (self.index + step) % len(self.schedules)
        self.row = 0

    # ---------------- settings page ----------------
    def rows(self) -> list[str]:
        schedule = self.schedule
        rows = ["cycles" if schedule.is_technique else "duration"]
        if schedule.is_technique and schedule.scored:
            rows.append("difficulty")
        rows += ["follows", "start"]
        return rows

    @property
    def current_row(self) -> str:
        return self.rows()[min(self.row, len(self.rows()) - 1)]

    def move_row(self, step: int) -> None:
        self.row = (min(self.row, len(self.rows()) - 1) + step) % len(self.rows())

    def change(self, step: int) -> None:
        """Left (-1) / right (+1) on the selected row."""
        row = self.current_row
        schedule = self.schedule
        if row == "cycles":
            low, high, unit = cycle_range(schedule)
            self.cycles[schedule.key] = max(low, min(high, schedule.cycles + step * unit))
        elif row == "duration":
            options = RHYTHM_DURATIONS_S
            current = min(range(len(options)), key=lambda i: abs(options[i] - self.duration_s))
            self.duration_s = options[max(0, min(len(options) - 1, current + step))]
        elif row == "difficulty":
            self.difficulty_index = max(0, min(len(DIFFICULTIES) - 1, self.difficulty_index + step))
        elif row == "follows":
            index = CONDITIONS.index(self.condition) if self.condition in CONDITIONS else 0
            self.condition = CONDITIONS[(index + step) % len(CONDITIONS)]

    def row_copy(self, row: str) -> tuple[str, str, str]:
        """(label, value, note) shown for one settings row."""
        schedule = self.schedule
        if row == "cycles":
            low, high, _ = cycle_range(schedule)
            return "Cycles", str(schedule.cycles), f"{minutes_label(schedule.total_s)} min · {low}-{high}"
        if row == "duration":
            return "Duration", minutes_label(self.duration_s), "min"
        if row == "difficulty":
            notes = {"easy": "wide route", "normal": "standard route", "hard": "narrow route"}
            return "Difficulty", self.difficulty.name, notes.get(self.difficulty.key, "")
        if row == "follows":
            value, note = CONDITION_COPY[self.condition]
            return "Condition", value, note
        return "Start", "", ""
