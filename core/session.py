"""Run lifecycle, input source and the per-frame snapshot (plan Section 8, M2).

One ``RunSession`` exists per Challenge run and survives its visual stages:
it owns the run's single target timeline, the history of input sources, and
pause / interrupt / resume.  Each frame the game builds one ``FrameSnapshot``
from it; gameplay, the HUD and the session log all read that snapshot, so they
cannot disagree about the source, the pause state or the phase shown (rule 3).

Policy:

* The source is the belt unless the keyboard was chosen explicitly (K or
  ``--keyboard-input``) or no belt is configured.  A belt that goes stale is
  *missing input*, never keyboard input and never an exhale (rule 6).
* Belt lost while the belt drives a running run: the target pauses, the
  current cycle is recorded as interrupted, and the run waits.  When valid
  signal is back the user resumes deliberately and the interrupted cycle
  restarts from its first sample (a full cycle boundary), so no evaluated
  cycle spans a gap.
* Visual stages only slice the run timeline for display; cycle numbers and
  run target time continue across them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from core.contracts import Phase, RunState, Source, TargetPhase, TargetSegment, Validity
from core.perception import EvidenceSample, detector_phase
from core.rhythm import ClockSegment, RunEvidence, SourceSpan, TargetPlan, observed_onsets
from core.timeline import (  # noqa: F401  (re-exported)
    _CUE_OF_TARGET, _TARGET_OF_CUE, cycle_at, cycle_start_s, run_cycles, stage_slice, target_timeline,
)


def resolve_source(keyboard_chosen: bool, belt_configured: bool, belt_fresh: bool) -> tuple[Source, Validity]:
    """Which input drives the game, and whether it is delivering evidence now."""
    if keyboard_chosen or not belt_configured:
        return Source.KEYBOARD, Validity.VALID
    return Source.SENSOR, (Validity.VALID if belt_fresh else Validity.DISCONNECTED)


@dataclass
class SourceSegment:
    """Ordered by played time (monotonic; target time can rewind on resume)."""

    source: Source
    start_played_s: float
    start_target_s: float
    end_played_s: float | None = None


@dataclass
class Interruption:
    cycle: int
    at_target_s: float
    at_played_s: float
    reason: str
    source: Source = Source.SENSOR  # the input that stopped; only it can restore the run
    restored: bool = False
    resumed_at_target_s: float | None = None  # the interrupted cycle's start


@dataclass
class RunSession:
    """Run-wide state shared by every visual stage of one Challenge run."""

    run_id: int
    pattern: str
    timeline: tuple[TargetSegment, ...]
    state: RunState = RunState.RUNNING
    played_s: float = 0.0  # run time actually played (pauses excluded, replays included); never rewinds
    source_segments: list[SourceSegment] = field(default_factory=list)
    interruptions: list[Interruption] = field(default_factory=list)
    # Evaluation evidence (plan M3): when target time ran (PC time), what drove
    # the game when (PC time), and every belt sample received during the run.
    plan: TargetPlan | None = None
    raw_increase_is_inhale: bool = False
    wear_start_s: float | None = None  # PC time of the session's first belt sample
    clock: list[ClockSegment] = field(default_factory=list)
    source_spans: list[SourceSpan] = field(default_factory=list)
    samples: list[EvidenceSample] = field(default_factory=list)
    # Display cache (plan M4, "cue and observed breath shown separately"): the
    # evaluator's onsets for the evidence so far; see ``display_onsets``.
    _shown_onsets: tuple = field(default=(-1, -1.0, ()), repr=False, compare=False)

    @property
    def cycles(self) -> int:
        return self.timeline[-1].cycle

    @property
    def duration_s(self) -> float:
        return self.timeline[-1].end_s

    @property
    def sources_used(self) -> set[Source]:
        return {segment.source for segment in self.source_segments}

    @property
    def source_label(self) -> str:
        used = self.sources_used
        if len(used) > 1:
            return "mixed"
        return "keyboard" if used == {Source.KEYBOARD} else "belt"

    @property
    def paused(self) -> bool:
        return self.state in (RunState.PAUSED_INPUT, RunState.PAUSED_USER)

    @property
    def can_resume(self) -> bool:
        return self.state == RunState.PAUSED_INPUT and bool(self.interruptions) and self.interruptions[-1].restored

    def observe_source(self, source: Source, target_s: float, host_s: float = 0.0) -> bool:
        """Record the driving source; True when a new source segment starts."""
        if self.source_segments and self.source_segments[-1].source == source:
            return False
        if self.source_segments:
            self.source_segments[-1].end_played_s = self.played_s
        self.source_segments.append(SourceSegment(source, self.played_s, target_s))
        self.source_spans.append(SourceSpan(source, host_s))
        return True

    # ---- run clock: target time as a function of PC time (frame-rate independent)
    @property
    def clock_running(self) -> bool:
        return bool(self.clock) and self.clock[-1].host_end_s is None

    def start_clock(self, host_s: float, target_s: float) -> ClockSegment:
        segment = ClockSegment(host_s, target_s)
        self.clock.append(segment)
        return segment

    def target_at(self, host_s: float) -> float:
        segment = self.clock[-1]
        return segment.target_start_s + (host_s - segment.host_start_s)

    def stop_clock(self, host_s: float, reason: str, target_cap_s: float | None = None) -> ClockSegment | None:
        """Stop target time at ``host_s`` (no later than the PC time it reached ``target_cap_s``)."""
        if not self.clock_running:
            return None
        segment = self.clock[-1]
        end = host_s
        if target_cap_s is not None:
            end = min(end, segment.host_start_s + (target_cap_s - segment.target_start_s))
        self.clock[-1] = ClockSegment(segment.host_start_s, segment.target_start_s,
                                      max(end, segment.host_start_s), reason)
        return self.clock[-1]

    def add_packet(self, packet: dict) -> None:
        """Keep one belt packet as evaluation evidence (frozen detector output, belt time)."""
        if packet.get("sample_id") is None:
            return
        self.samples.append(EvidenceSample(
            sample_id=packet["sample_id"], epoch=packet["epoch"], sample_time_s=packet["sample_time_s"],
            host_arrival_s=round(packet["host_s"], 9),  # as serialized in the log (replay equality)
            raw=packet.get("raw"),
            phase=detector_phase(packet.get("stable_phase")) if packet.get("stable_available") else Phase.UNKNOWN,
            timing_valid=bool(packet.get("timing_valid")), gap_before=int(packet.get("gap_before") or 0),
        ))

    def display_onsets(self, host_s: float, every_s: float = 0.5) -> tuple:
        """Breath onsets for the screen: ``core.rhythm.observed_onsets`` of the evidence so far.

        The evaluator's own units, quality rules and extraction, so a paused,
        keyboard or excluded span never shows a turn.  Recomputed at most every
        ``every_s`` of PC time when new samples arrived (a run has ~10 samples/s).
        """
        count, at, onsets = self._shown_onsets
        if count != len(self.samples) and (host_s - at >= every_s or host_s < at):
            onsets = tuple(observed_onsets(self.evidence()))
            self._shown_onsets = (len(self.samples), host_s, onsets)
        return onsets

    def evidence(self) -> RunEvidence:
        return RunEvidence(
            run_id=self.run_id, plan=self.plan, samples=tuple(self.samples), clock=tuple(self.clock),
            sources=tuple(self.source_spans), raw_increase_is_inhale=self.raw_increase_is_inhale,
            final_state=self.state.value, interruptions=len(self.interruptions),
            wear_start_s=self.wear_start_s,
        )

    def advance(self, played_dt: float) -> None:
        """Target time advanced by ``played_dt`` while running."""
        self.played_s += max(0.0, played_dt)

    def input_lost(self, target_s: float, reason: str = "signal lost",
                   source: Source = Source.SENSOR) -> Interruption | None:
        """The driving input stopped: pause and mark the current cycle interrupted."""
        if self.state != RunState.RUNNING:
            if self.interruptions and self.state == RunState.PAUSED_INPUT:
                self.interruptions[-1].restored = False  # lost again before the user resumed
            return None
        self.state = RunState.PAUSED_INPUT
        interruption = Interruption(cycle_at(self.timeline, target_s), target_s, self.played_s, reason, source)
        self.interruptions.append(interruption)
        return interruption

    def input_restored(self, source: Source) -> bool:
        """``source`` delivers valid input again; the run stays paused until resume().

        Only the input that stopped restores the run: switching to keys while
        the belt is silent never stands in for the belt (rule 6).  True on the change.
        """
        if self.state != RunState.PAUSED_INPUT or self.interruptions[-1].restored:
            return False
        if source != self.interruptions[-1].source:
            return False
        self.interruptions[-1].restored = True
        return True

    def resume(self) -> float | None:
        """Deliberate resume: returns the target time to restart from (start of the interrupted cycle)."""
        if not self.can_resume:
            return None
        interruption = self.interruptions[-1]
        interruption.resumed_at_target_s = cycle_start_s(self.timeline, interruption.cycle)
        self.state = RunState.RUNNING
        return interruption.resumed_at_target_s

    def finish(self, state: RunState = RunState.COMPLETE) -> None:
        if self.source_segments and self.source_segments[-1].end_played_s is None:
            self.source_segments[-1].end_played_s = self.played_s
        self.state = state

    def record(self) -> dict:
        """Run-level facts for the log (plan Section 6, run record)."""
        return {
            "run_id": self.run_id,
            "pattern": self.pattern,
            "run_state": self.state.value,
            "cycles_planned": self.cycles,
            "target_duration_s": round(self.duration_s, 3),
            "input_source": self.source_label,
            "played_s": round(self.played_s, 3),
            "source_segments": [
                {"source": s.source.value, "start_played_s": round(s.start_played_s, 3),
                 "end_played_s": None if s.end_played_s is None else round(s.end_played_s, 3),
                 "start_target_s": round(s.start_target_s, 3)}
                for s in self.source_segments
            ],
            "interrupted_cycles": [i.cycle for i in self.interruptions],
            "interruptions": [
                {"cycle": i.cycle, "at_target_s": round(i.at_target_s, 3),
                 "at_played_s": round(i.at_played_s, 3), "reason": i.reason,
                 "resumed_at_target_s": i.resumed_at_target_s}
                for i in self.interruptions
            ],
        }


@dataclass(frozen=True)
class FrameSnapshot:
    """One resolved decision per frame, read by gameplay, HUD and log (rule 3)."""

    source: Source
    validity: Validity
    phase: Phase                 # what the driving input reports (UNKNOWN when it delivers nothing)
    control_phase: int | None    # game phase code driving the character; None = frozen
    run_state: RunState | None   # None outside a Challenge run
    target_phase: TargetPhase | None
    target_s: float | None       # run target time of target_phase and cycle (the same instant)
    cycle: int | None
    can_resume: bool = False

    @property
    def paused(self) -> bool:
        return self.run_state in (RunState.PAUSED_INPUT, RunState.PAUSED_USER)

    @property
    def signal_lost(self) -> bool:
        return self.validity == Validity.DISCONNECTED

    @property
    def source_name(self) -> str:
        return "KEYBOARD" if self.source == Source.KEYBOARD else "BELT"

    @property
    def target_label(self) -> str:
        """Target name shown on screen and written to the log (one source for both)."""
        return {TargetPhase.IN: "INHALE", TargetPhase.HOLD: "HOLD", TargetPhase.EX: "EXHALE"}.get(
            self.target_phase, "")

    @property
    def target_cue_code(self) -> int | None:
        return _CUE_OF_TARGET.get(self.target_phase)

    @property
    def phase_label(self) -> str:
        if self.signal_lost:
            return "SIGNAL LOST"
        return {Phase.IN: "INHALE", Phase.EX: "EXHALE", Phase.NEUTRAL: "NEUTRAL"}.get(self.phase, "UNKNOWN")


_PHASE_OF_CODE = {1: Phase.IN, 0: Phase.EX, 2: Phase.NEUTRAL}


def build_snapshot(source: Source, validity: Validity, phase_code: int | None,
                   session: RunSession | None, target_s: float | None,
                   stage_end_s: float | None = None) -> FrameSnapshot:
    """Resolve this frame's input and run state into one snapshot.

    ``target_s`` is the frame's one authoritative run target time.  On the
    frame a visual stage reaches its end (``stage_end_s``) the target is still
    that stage's last segment; the next stage starts on the next frame.
    """
    usable = validity in (Validity.VALID, Validity.UNCERTAIN) and phase_code in _PHASE_OF_CODE
    phase = _PHASE_OF_CODE[phase_code] if usable else Phase.UNKNOWN
    target_phase = cycle = None
    if session is not None and target_s is not None:
        end = session.duration_s if stage_end_s is None else min(stage_end_s, session.duration_s)
        target_s = min(max(target_s, 0.0), end - 1e-6)  # one instant for time, phase and cycle
        cycle = cycle_at(session.timeline, target_s)
        target_phase = next((s.phase for s in session.timeline if s.start_s <= target_s < s.end_s),
                            session.timeline[-1].phase)
    return FrameSnapshot(
        source=source, validity=validity, phase=phase,
        control_phase=phase_code if usable else None,
        run_state=session.state if session is not None else None,
        target_phase=target_phase, target_s=target_s, cycle=cycle,
        can_resume=session.can_resume if session is not None else False,
    )
