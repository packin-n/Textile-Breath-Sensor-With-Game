"""Shared data contracts and pipeline identifiers of the rhythm trainer (plan Sections 5-6).

These types are the vocabulary passed between the sample stream, perception,
session controller, rhythm evaluator, logger and replay.  They are immutable;
each module owns the logic that produces them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# Identifiers written into every new log together with the resolved configuration.
DETECTOR_ID = "pc-stable-v1"            # frozen detector, unchanged (tools/adaptive_phase.py)
TIME_BASIS_ID = "device-time-v1"        # belt clock drives detection; one fixed offset per run
EVENTS_ID = "breath-events-v1"          # confirmed transitions, support-extreme onset
METRICS_ID = "rhythm-metrics-v2"        # matching and metrics (plan Section 7); v2: wider window
METRICS_V1_ID = "rhythm-metrics-v1"     # window of logs before 2026-10-12, kept for replay and as a check
RUNTIME_ID = "rhythm-runtime-v2"        # the combination above, as run live

PIPELINE_IDS = {
    "detector": DETECTOR_ID,
    "time_basis": TIME_BASIS_ID,
    "events": EVENTS_ID,
    "metrics": METRICS_ID,
    "runtime": RUNTIME_ID,
}


class Validity(str, Enum):
    """Whether a sample or observation may be used as evidence (plan rule 6)."""

    WARMUP = "WARMUP"              # detector history not yet sufficient
    VALID = "VALID"
    UNCERTAIN = "UNCERTAIN"        # usable but flagged (e.g. spike)
    MISSING = "MISSING"            # expected sample not received
    DISCONNECTED = "DISCONNECTED"  # stream stale or closed
    ERROR = "ERROR"                # unparsable or impossible value (e.g. open contact)


class Phase(str, Enum):
    """Observed breath phase.  NEUTRAL is valid low slope; UNKNOWN is no evidence."""

    IN = "IN"
    EX = "EX"
    NEUTRAL = "NEUTRAL"
    UNKNOWN = "UNKNOWN"


class TargetPhase(str, Enum):
    """Phase the user is asked to perform."""

    IN = "IN"
    HOLD = "HOLD"
    EX = "EX"


class Source(str, Enum):
    """What drives the game.  Keyboard is explicit practice, never breathing evidence."""

    SENSOR = "SENSOR"
    KEYBOARD = "KEYBOARD"


class RunState(str, Enum):
    READY = "READY"
    WARMUP = "WARMUP"
    RUNNING = "RUNNING"
    PAUSED_INPUT = "PAUSED_INPUT"  # signal lost: target paused, cycle interrupted
    PAUSED_USER = "PAUSED_USER"
    FINISHING = "FINISHING"
    COMPLETE = "COMPLETE"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class SensorSample:
    """One belt sample, identified by its device epoch and sequence number."""

    sample_id: int
    epoch: int                       # increments on device reset / reconnect
    device_ms: float | None          # belt clock, if the packet carries one
    sample_time_s: float             # time used for detection (device time within the epoch)
    host_arrival_s: float            # PC monotonic time the line was read
    raw: float | None
    firmware_filtered: float | None = None   # diagnostic only
    firmware_phase: str | None = None        # diagnostic only
    validity: Validity = Validity.VALID
    invalid_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class BreathEvent:
    """A confirmed detector transition (plan 7.1)."""

    phase: Phase                     # phase entered
    previous_phase: Phase
    onset_s: float                   # support-extreme time (signal turning point)
    confirmed_s: float               # sample time at which the detector confirmed it
    onset_method: str
    epoch: int
    support_first_id: int
    support_last_id: int
    validity: Validity = Validity.VALID


@dataclass(frozen=True)
class TargetSegment:
    """One cued phase of the run's single target timeline."""

    phase: TargetPhase
    start_s: float                   # run target time, pauses excluded
    end_s: float
    cycle: int                       # 1-based cycle number within the run

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class InputSnapshot:
    """The one resolved input decision per frame, shared by gameplay, HUD and log (rule 3)."""

    source: Source
    validity: Validity
    phase: Phase
    level: float | None              # continuous feedback signal, None when not valid
    sample_id: int | None = None
    sample_time_s: float | None = None
    notes: tuple[str, ...] = field(default=())
