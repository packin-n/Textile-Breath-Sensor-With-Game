import argparse
import math
import re
import sys
import time
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import pygame

from ui.layout import clamp_overlay_position, fit_text, responsive_layout
from ui.physics import (
    CUSHION_FRACTION, AmplitudeControl, VerticalMotion, cushion, motion_name, step_vertical_motion,
    step_zen_response, zen_pose_from_response, zen_scale, ZenAmplitudeResponse,
)
from ui.calibration_runtime import CalibrationRuntime
from ui.challenge_setup import CONDITIONS, RHYTHM_DURATIONS_S, ChallengeSetup
from ui.fit_check import FIT_CHECK_MAX_S, assess_fit_check
from ui.challenge_path import (
    NATURAL_SCHEDULE, SCHEDULE_PRESETS, CueSchedule,
    MENU_SCHEDULES, SCHEDULE_DESCRIPTIONS,
    CueWindow, build_gates, build_reachable_path,
    cue_phase_at, route_shape, split_cycles,
    DIFFICULTIES, NORMAL, Difficulty, control_mapping, technique_corridor,
    gate_segments, path_center_at, timeline_duration, CHARACTER_LAG_S, route_time_at_character,
)
from collections import deque

# Route drawn this long after cue time; set from --route-delay, logged per run.
# Default 0.3 s from P004 onwards (P002/P003 ran at CHARACTER_LAG_S = 0.6 s).
DEFAULT_ROUTE_DELAY_S = 0.3
ROUTE_DELAY_S = DEFAULT_ROUTE_DELAY_S

from core.contracts import Phase, RunState as RunLifecycle, Source, TargetPhase, Validity
from core.input_stream import SampleClock
from core.rhythm import OPEN_CONTACT_RAW, TargetPlan, evaluate, matching_window_s
from core.session import (
    RunSession, build_snapshot, resolve_source, run_cycles, stage_slice, target_timeline,
)
from tools.marked_capture import SoundWorker
from tools.realtime_phase_ab import RealtimePhaseAB
from tools.session_logger import SessionLogger
from ui.frame_timing import FrameTimer, LatencyMeter
from ui.rhythm_strip import strip_view
from tools.telemetry import DEFAULT_PORT as TELEMETRY_DEFAULT_PORT, TelemetrySender

try:
    import serial  # pyserial
except Exception:
    serial = None


# -----------------------------
# Serial input (optional)
# Expected line examples:
#   breath=0.63,phase=1
#   amp=0.63,phase=IN
#   rs=72.35,phase=EX
#   0.63,1
#   123.4
#   Rsensor: 123.4
# -----------------------------
LINE_PATTERNS = [
    re.compile(
        r"breath\s*=\s*(?P<breath>[-+]?\d*\.?\d+)\s*,\s*phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)",
        re.I,
    ),
    re.compile(
        r"amp\s*=\s*(?P<breath>[-+]?\d*\.?\d+)\s*,\s*phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)",
        re.I,
    ),
    re.compile(r"(?P<breath>[-+]?\d*\.?\d+)\s*,\s*(?P<phase>[A-Za-z0-9_+-]+)", re.I),
]

RS_PHASE_PATTERNS = [
    re.compile(r"rs\s*=\s*(?P<rs>[-+]?\d*\.?\d+)\s*,\s*phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)", re.I),
    re.compile(r"(?:rsensor|resistance)\s*[:=]\s*(?P<rs>[-+]?\d*\.?\d+)\s*,\s*phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)", re.I),
]

RS_PATTERNS = [
    re.compile(r"rs\s*[:=]\s*(?P<rs>[-+]?\d*\.?\d+)", re.I),
    re.compile(r"(?:rsensor|direnc|resistance)\s*[:=]\s*(?P<rs>[-+]?\d*\.?\d+)", re.I),
    re.compile(r"^\s*(?P<rs>[-+]?\d*\.?\d+)\s*$", re.I),
]

RAW_PATTERN = re.compile(r"(?:^|,)\s*raw\s*=\s*(?P<raw>[-+]?\d*\.?\d+)", re.I)
STABLE_PHASE_PATTERN = re.compile(r"(?:^|,)\s*stable_phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)", re.I)
CONFIDENCE_PATTERN = re.compile(r"(?:^|,)\s*(?:confidence|stable_confidence)\s*=\s*(?P<confidence>[-+]?\d*\.?\d+)", re.I)
CONFIDENCE_OK_PATTERN = re.compile(r"(?:^|,)\s*confidence_ok\s*=\s*(?P<ok>1|0|true|false|yes|no)", re.I)
PACKET_FIELD_PATTERN = re.compile(r"(?:^|,)\s*(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<value>[^,\r\n]+)")


def normalize_phase_token(token: str):
    t = token.strip().upper()
    if t in ("1", "IN", "INHALE", "I", "UP"):
        return 1  # inhale
    if t in ("0", "EX", "EXHALE", "E", "DOWN"):
        return 0  # exhale
    if t in ("2", "HOLD", "H", "MID", "PAUSE"):
        return 2  # hold
    return None


def parse_line(line: str):
    line = line.strip()
    for pat in LINE_PATTERNS:
        m = pat.match(line)
        if not m:
            continue
        breath = float(m.group("breath"))
        phase = normalize_phase_token(m.group("phase"))
        return breath, phase
    return None, None


def parse_resistance(line: str):
    line = line.strip()
    for pat in RS_PATTERNS:
        m = pat.search(line)
        if m:
            return float(m.group("rs"))
    return None


def parse_rs_phase(line: str):
    line = line.strip()
    for pat in RS_PHASE_PATTERNS:
        m = pat.search(line)
        if m:
            rs = float(m.group("rs"))
            phase = normalize_phase_token(m.group("phase"))
            return rs, phase
    return None, None


def parse_raw(line: str):
    match = RAW_PATTERN.search(line.strip())
    return float(match.group("raw")) if match else None


def parse_stable_phase_confidence(line: str):
    """Parse PC-side A/B fields without deciding a confidence threshold."""

    stable_match = STABLE_PHASE_PATTERN.search(line)
    confidence_match = CONFIDENCE_PATTERN.search(line)
    ok_match = CONFIDENCE_OK_PATTERN.search(line)
    stable = normalize_phase_token(stable_match.group("phase")) if stable_match else None
    confidence = float(confidence_match.group("confidence")) if confidence_match else None
    confidence_ok = None
    if ok_match:
        confidence_ok = ok_match.group("ok").lower() in ("1", "true", "yes")
    return stable, confidence, confidence_ok


def parse_game_packet(line: str):
    """Parse order-independent firmware/PC fields without inventing values."""

    return {
        match.group("key").lower(): match.group("value").strip()
        for match in PACKET_FIELD_PATTERN.finditer(line.strip())
    }


class SerialReader:
    def __init__(self, port: str | None, baud: int = 9600, timeout: float = 0.01,
                 ser=None, phase_ab=None, monotonic=time.monotonic):
        if ser is None:
            if serial is None:
                raise RuntimeError("pyserial not installed. Run: pip install pyserial")
            ser = serial.Serial(port, baudrate=baud, timeout=timeout)
        self.ser = ser
        self.port, self.baud, self.timeout = port, baud, timeout
        self.phase_ab = phase_ab or RealtimePhaseAB()
        self.monotonic = monotonic
        self.last_ok_time = 0.0
        self.latest_breath = None
        self.latest_phase = None
        self.latest_raw = None
        self.latest_filtered = None
        self.latest_firmware_phase = None
        self.latest_stable_phase = None
        self.latest_confidence = None
        self.latest_confidence_ok = None
        self.latest_normalized_slope = None
        self.latest_normalized_amp = None
        self.latest_robust_span = None
        self.amplitude_listener = None
        self.stable_available = False
        self.stable_unavailable_reason = "waiting for raw samples"
        self.packet_sequence = 0
        self.latest_packet = None
        # Every accepted packet with its own detector output, for consumers that
        # must see each sample once (calibration, session log): packets_since().
        # Nothing is ever evicted automatically: only discard_through(), called
        # by the game once every active consumer has read a packet, removes it.
        self.recent_packets = deque()
        self.sample_clock = SampleClock()
        self._serial_buffer = bytearray()
        self._previous_host_s = None
        self._previous_device_ms = None
        # Resistance fallback state (for simple numeric firmware output)
        self.rs_filt = None
        self.rs_min = None
        self.rs_max = None
        self.prev_norm = None

    def _read_complete_line(self):
        """Frame serial bytes by newline without losing timeout-split packets.

        At 9600 baud the full telemetry line takes longer than the historical
        10 ms serial timeout.  ``readline`` therefore returned and discarded
        partial fields such as ``filtered=10`` / ``24.000,amp=...``.  Real
        pyserial ports expose ``in_waiting`` and ``read``; simple test doubles
        continue to use their existing ``readline`` path.
        """
        if hasattr(self.ser, "in_waiting") and hasattr(self.ser, "read"):
            waiting = int(self.ser.in_waiting or 0)
            if waiting:
                self._serial_buffer.extend(self.ser.read(waiting))
            if b"\n" not in self._serial_buffer:
                return b""
            line, _, remainder = self._serial_buffer.partition(b"\n")
            self._serial_buffer = bytearray(remainder)
            return line.rstrip(b"\r") + b"\n"
        return self.ser.readline()

    def poll(self):
        """Process every complete line waiting on the port, in order (plan M1).

        Reading one line per frame let a backlog build up after a render stall
        and fed the detector compressed timing; draining keeps each sample on
        its own belt time.
        """
        while True:
            try:
                line = self._read_complete_line().decode(errors="ignore")
            except Exception:
                return
            if not line:
                return  # no complete line left: everything received has been processed
            self._process_line(line)

    def reopen(self) -> bool:
        """Close and reopen the serial port (Fit Check redo after a lost connection).

        Only a reader opened from a port name can reopen; the NodeMCU resets when
        the port opens, which the sample clock records as a new device epoch.
        """
        if self.port is None or serial is None:
            return False
        try:
            self.ser.close()
        except Exception:
            pass
        try:
            self.ser = serial.Serial(self.port, baudrate=self.baud, timeout=self.timeout)
        except Exception:
            return False
        self._serial_buffer = bytearray()
        return True

    def discard_through(self, sequence: int) -> None:
        """Forget packets every consumer has read (sequence numbers up to ``sequence``)."""
        while self.recent_packets and self.recent_packets[0]["sequence"] <= sequence:
            self.recent_packets.popleft()

    def _store_detector_fields(self):
        """Record this packet's own detector / validity result in it (every branch)."""
        if self.latest_packet is not None:
            self.latest_packet.update({
                "stable_phase": self.latest_stable_phase,
                "stable_confidence": self.latest_confidence,
                "confidence_ok": self.latest_confidence_ok,
                "stable_normalized_slope": self.latest_normalized_slope,
                "stable_normalized_amp": self.latest_normalized_amp,
                "stable_robust_span": self.latest_robust_span,
                "stable_available": self.stable_available,
                "stable_unavailable_reason": self.stable_unavailable_reason,
            })

    def has_buffered_line(self) -> bool:
        """True while a complete line is still waiting in the reader's own buffer."""
        return b"\n" in self._serial_buffer

    def packets_since(self, sequence: int) -> list:
        """Accepted packets with a sequence number above ``sequence``, oldest first."""
        return [packet for packet in self.recent_packets if packet["sequence"] > sequence]

    def _reset_detector_history(self):
        """New device epoch: no detector window may span the reset."""
        if isinstance(self.phase_ab, RealtimePhaseAB):
            self.phase_ab = RealtimePhaseAB(self.phase_ab.detector.config)

    def _process_line(self, line: str):
        host_s = self.monotonic()
        fields = parse_game_packet(line)
        packet_raw = parse_raw(line)
        if packet_raw is not None:
            self.latest_raw = packet_raw
        try:
            packet_filtered = float(fields["filtered"]) if "filtered" in fields else None
        except (TypeError, ValueError):
            packet_filtered = None
        self.latest_filtered = packet_filtered
        field_phase = normalize_phase_token(fields["phase"]) if "phase" in fields else None
        self.latest_firmware_phase = field_phase
        try:
            device_ms = float(fields["ms"]) if "ms" in fields else None
        except (TypeError, ValueError):
            device_ms = None
        stamp = self.sample_clock.stamp(device_ms, host_s)
        if stamp is None:
            return  # duplicate device timestamp: the sample was already processed
        if stamp.new_epoch and stamp.sample_id > 0:
            self._reset_detector_history()
            self._previous_device_ms = None
        sample_period_s = None
        if device_ms is not None and self._previous_device_ms is not None and device_ms > self._previous_device_ms:
            sample_period_s = (device_ms - self._previous_device_ms) / 1000.0
        elif self._previous_host_s is not None and host_s > self._previous_host_s:
            sample_period_s = host_s - self._previous_host_s
        self._previous_host_s = host_s
        if device_ms is not None:
            self._previous_device_ms = device_ms
        self.packet_sequence += 1
        self.latest_packet = {
            "host_s": host_s,
            "read_perf_s": time.perf_counter(),  # fine clock for software latency only (not logged)
            "raw": packet_raw,
            "filtered": packet_filtered,
            "firmware_phase": {1: "IN", 2: "HOLD", 0: "EX"}.get(field_phase),
            "device_ms": device_ms,
            "sample_period_s": sample_period_s,
            "serial_line": line.strip(),
            "sequence": self.packet_sequence,
            "sample_id": stamp.sample_id,
            "epoch": stamp.epoch,
            "sample_time_s": stamp.sample_time_s,
            "time_basis": stamp.time_basis,
            "timing_valid": stamp.timing_valid,
            "gap_before": stamp.gap_before,
            "amp": None,
        }
        self.recent_packets.append(self.latest_packet)
        if getattr(self, "first_host_s", None) is None:
            self.first_host_s = round(host_s, 9)  # wear time starts with the first belt sample
        if packet_raw is not None:
            self.last_ok_time = time.time()  # a raw sample is the belt delivering, with or without amp

        if packet_raw is None:
            self.latest_stable_phase = None
            self.latest_confidence = None
            self.latest_confidence_ok = None
            self.latest_normalized_slope = None
            self.latest_normalized_amp = None
            self.latest_robust_span = None
            self.stable_available = False
            self.stable_unavailable_reason = "current packet has no raw field"
            self._store_detector_fields()
        elif not stamp.timing_valid:
            # No belt timestamp: its PC arrival time depends on frame rate and
            # batching, so it never enters detection (rules 1 and 6).
            self.latest_stable_phase = None
            self.latest_confidence = None
            self.latest_confidence_ok = None
            self.latest_normalized_slope = None
            self.latest_normalized_amp = None
            self.latest_robust_span = None
            self.stable_available = False
            self.stable_unavailable_reason = "packet has no device time"
            self._store_detector_fields()
        else:
            try:
                firmware_name = {1: "IN", 2: "HOLD", 0: "EX"}.get(field_phase)
                # Belt time (device-time-v1), not PC arrival time.
                ab_sample = self.phase_ab.update(
                    stamp.sample_time_s, packet_raw, firmware_name, packet_filtered
                )
                self.stable_available = ab_sample.available
                self.latest_stable_phase = (
                    normalize_phase_token(ab_sample.stable_phase) if ab_sample.available else None
                )
                self.latest_confidence = ab_sample.stable_confidence
                self.latest_confidence_ok = ab_sample.confidence_ok if ab_sample.available else None
                self.latest_normalized_slope = ab_sample.normalized_slope_per_s
                self.latest_normalized_amp = ab_sample.normalized_amp
                self.latest_robust_span = ab_sample.robust_span
                self.stable_unavailable_reason = ab_sample.unavailable_reason
                self._store_detector_fields()
                listener = getattr(self, "amplitude_listener", None)
                if listener is not None and ab_sample.available:
                    # Called once per sensor sample with an exhale-positive
                    # amplitude: Fit Check may set a per-wear polarity in
                    # which raw increase is inhale.
                    config = getattr(getattr(self.phase_ab, "detector", None), "config", None)
                    sign = -1.0 if getattr(config, "raw_increase_is_inhale", False) else 1.0
                    listener(sign * ab_sample.normalized_amp, host_s, device_ms, key=self.packet_sequence)
            except Exception as exc:
                # Never let a PC-side experiment interrupt firmware input.
                self.latest_stable_phase = None
                self.latest_confidence = None
                self.latest_confidence_ok = None
                self.latest_normalized_slope = None
                self.latest_normalized_amp = None
                self.latest_robust_span = None
                self.stable_available = False
                self.stable_unavailable_reason = f"stable adapter error: {type(exc).__name__}"
                self._store_detector_fields()

        rs, rs_phase = parse_rs_phase(line)
        if rs is not None:
            self._update_from_rs(rs, rs_phase)
            return

        breath = None
        phase = field_phase
        try:
            if "amp" in fields:
                breath = float(fields["amp"])
            elif "breath" in fields:
                breath = float(fields["breath"])
        except (TypeError, ValueError):
            breath = None
        if breath is None:
            breath, parsed_phase = parse_line(line)
            if phase is None:
                phase = parsed_phase
        if breath is None:
            rs_only = parse_resistance(line)
            if rs_only is None:
                return
            self._update_from_rs(rs_only, None)
            return

        if 0.0 <= breath <= 1.0:
            b = breath
        else:
            b = max(0.0, min(1.0, (breath + 100.0) / 200.0))

        self.latest_breath = b
        if self.latest_packet is not None:
            self.latest_packet["amp"] = b  # this sample's own amplitude, for its log row
        self.latest_phase = phase
        self.latest_firmware_phase = phase
        if self.latest_packet is not None:
            self.latest_packet["firmware_phase"] = {1: "IN", 2: "HOLD", 0: "EX"}.get(phase)
        self.last_ok_time = time.time()

    def replace_phase_adapter(self, adapter):
        """Install a passed calibration adapter and force an explicit warm-up."""

        self.phase_ab = adapter
        self.latest_stable_phase = None
        self.latest_confidence = None
        self.latest_confidence_ok = None
        self.latest_normalized_slope = None
        self.latest_normalized_amp = None
        self.latest_robust_span = None
        self.stable_available = False
        self.stable_unavailable_reason = "calibrated adapter warming up"

    def _update_from_rs(self, rs: float, phase_hint):
        alpha = 0.22
        if self.rs_filt is None:
            self.rs_filt = rs
        self.rs_filt = (1.0 - alpha) * self.rs_filt + alpha * rs

        if self.rs_min is None or self.rs_max is None:
            self.rs_min = self.rs_filt
            self.rs_max = self.rs_filt
        else:
            # Fast expand, slow shrink for drift stability.
            if self.rs_filt < self.rs_min:
                self.rs_min = self.rs_filt
            else:
                self.rs_min += 0.001 * (self.rs_filt - self.rs_min)
            if self.rs_filt > self.rs_max:
                self.rs_max = self.rs_filt
            else:
                self.rs_max += 0.001 * (self.rs_filt - self.rs_max)

        span = max(6.0, self.rs_max - self.rs_min)
        b = max(0.0, min(1.0, (self.rs_filt - self.rs_min) / span))
        prev = b if self.prev_norm is None else self.prev_norm
        slope = b - prev
        self.prev_norm = b

        if phase_hint in (0, 1, 2):
            phase = phase_hint
        elif slope > 0.004:
            phase = 1
        elif slope < -0.004:
            phase = 0
        else:
            phase = 2

        self.latest_breath = b
        if self.latest_packet is not None:
            self.latest_packet["amp"] = b  # this sample's own amplitude, for its log row
        self.latest_phase = phase
        self.last_ok_time = time.time()

    def is_alive(self, max_age_s: float = 0.5) -> bool:
        return (time.time() - self.last_ok_time) < max_age_s


@dataclass
class BreathState:
    breath: float = 0.0
    phase: int = 2  # 1 inhale, 2 hold, 0 exhale
    firmware_phase: int = 2
    using_serial: bool = False
    slope: float = 0.0
    stable_phase: int | None = None
    confidence: float | None = None
    confidence_ok: bool | None = None
    stable_available: bool = False
    stable_unavailable_reason: str = "not connected"
    keyboard_active: bool = False  # keys drive the game (no belt, or K pressed with the belt on)
    keyboard_level: float = 0.0


@dataclass
class LevelConfig:
    name: str
    desc: str
    visual_speed: float
    corridor_half_width: float
    gate_interval_s: float


@dataclass
class RunState:
    mode: str
    level_index: int = 0
    level_name: str = ""
    level_desc: str = ""
    scroll_speed: float = 220.0
    player_x: float = 220.0
    player_y: float = 288.0
    player_vy: float = 0.0
    player_r: int = 22
    calm: float = 0.0
    tick_timer: float = 0.0
    intro_timer: float = 1.8
    session_time: float = 0.0
    cues: list = field(default_factory=list)
    path: list = field(default_factory=list)
    gates: list = field(default_factory=list)
    active_time: float = 0.0
    duration_s: float = 0.0
    preview_timer: float = 0.0
    corridor_half_width: float = 0.18
    schedule_label: str = ""
    schedule_bpm: float = 0.0
    schedule_slow_opt_in: bool = False
    schedule_key: str = ""
    schedule_cycles: int = 0  # 0 = rhythm preset repeated for session_duration_s
    scored: bool = True  # False = practice pattern: timing evaluated and shown as practice
    difficulty_key: str = ""
    control_centre: float = 0.5  # character height = centre + gain * breath amplitude
    control_gain: float = 0.40
    run_id: int = 0  # Challenge runs of a session: 1, 2, ... (kept across stages)
    session: object = None  # RunSession: one target timeline, sources, interruptions (kept across stages)
    stage_start_s: float = 0.0  # run target time at which this visual stage starts
    pacer: bool = False  # control condition: the character follows the cue; timing evaluated, hidden
    cue_only: bool = False  # control condition without the game: only the cue is drawn; timing evaluated, hidden
    session_duration_s: float = 180.0
    logged_gate_times: set = field(default_factory=set)
    control_fraction_raw: float | None = None  # uncompressed breath height (playfield fraction), logged
    observation_mode: bool = False
    zen_visual_response: float = 0.5
    zen_visual_scale: float = 1.32  # zen_scale(0.5)


@dataclass(frozen=True)
class ChallengeOptions:
    schedule: CueSchedule = NATURAL_SCHEDULE
    session_duration_s: float = 180.0
    difficulty: Difficulty = NORMAL  # breathing techniques only


# One continuous stage per run (owner decision 2026-10-11): stage breaks
# paused the target for a route preview and split the evaluation; the route
# preview now happens once, before the run's clock starts.
LEVELS = [
    LevelConfig("Challenge", "One continuous run", 135.0, 0.17, 6.0),
]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def phase_name(phase: int):
    if phase == 1:
        return "INHALE"
    if phase == 2:
        return "NEUTRAL"
    return "EXHALE"


def cue_name(phase: int):
    """Target (cue) phase name: a cued pause is a HOLD, unlike detected neutral."""
    if phase == 2:
        return "HOLD"
    return phase_name(phase)


def phase_hint(phase: int):
    if phase == 1:
        return "IN~"
    if phase == 2:
        return "HOLD"
    return "EX~"


def session_length_label(duration_s: float) -> str:
    minutes = round(duration_s / 60)
    return "1 min tutorial" if minutes == 1 else f"{minutes} min session"


def _cycles_label(cycles: int, total_s: float) -> str:
    total = round(total_s)
    return f"{cycles} cycles ({total // 60}:{total % 60:02d})"


def challenge_length_label(schedule: CueSchedule, duration_s: float) -> str:
    """Techniques run whole cycles; rhythm presets run the selected length."""
    if schedule.is_technique:
        return _cycles_label(schedule.cycles, schedule.total_s)
    return session_length_label(duration_s)


def schedule_summary(run) -> str:
    length = (_cycles_label(run.schedule_cycles, run.session_duration_s) if run.schedule_cycles
              else session_length_label(run.session_duration_s))
    practice = " · practice, no score" if not run.scored else ""
    return f"{run.schedule_label} · {run.schedule_bpm:.1f} BPM cue · {length}{practice}"


def zen_response_name(phase: int):
    return {1: "EXPAND + LIFT", 2: "SOFT PULSE", 0: "SETTLE"}.get(phase, "SOFT PULSE")


def lerp_color(c1, c2, t):
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def draw_gradient(screen, c_top, c_bottom, cache: dict | None = None):
    """Vertical sky gradient; with ``cache`` it is drawn once per window size and colours."""
    key = (screen.get_size(), c_top, c_bottom)
    surface = cache.get(key) if cache is not None else None
    if surface is None:
        w, h = key[0]
        surface = pygame.Surface((w, h))
        for y in range(h):
            t = y / max(1, h - 1)
            pygame.draw.line(surface, lerp_color(c_top, c_bottom, t), (0, y), (w, y))
        if cache is not None:
            if len(cache) >= 4:
                cache.clear()  # old window sizes
            cache[key] = surface
    screen.blit(surface, (0, 0))


def draw_ocean_layers(screen, t_now, floor_y):
    w, h = screen.get_width(), screen.get_height()
    for band in range(3):
        base_y = floor_y + band * 18
        amp = 14 + 5 * band
        color = [(84, 200, 196), (66, 177, 188), (57, 154, 176)][band]
        points = [(0, h)]
        for x in range(0, w + 40, 20):
            y = base_y + math.sin(t_now * (0.9 + 0.12 * band) + x * 0.013 + band) * amp
            points.append((x, y))
        points.append((w, h))
        pygame.draw.polygon(screen, color, points)


def draw_rain_streaks(screen, t_now):
    w, h = screen.get_width(), screen.get_height()
    for i in range(28):
        x = (i * 71 + int(t_now * 90)) % (w + 200) - 100
        y = (i * 53 + int(t_now * 40)) % (h + 160) - 80
        pygame.draw.line(screen, (180, 225, 236), (x, y), (x + 28, y + 42), 1)


def smile_points(cx, cy, r, steps=16):
    """Points of an upturned smile: the lower arc of an ellipse under the eyes.

    Screen y grows downwards, so the middle point is the lowest one.  (The
    previous mouth used the upper half of the ellipse and read as a frown.)
    """
    half_w, half_h = 0.30 * r, 0.20 * r
    centre_y = cy + 0.06 * r
    return [
        (cx + half_w * math.cos(angle), centre_y + half_h * math.sin(angle))
        for angle in (0.30 + (math.pi - 0.60) * i / steps for i in range(steps + 1))
    ]


def draw_happy_face(screen, cx, cy, r, t_now):
    """Friendly face scaled to the body radius: soft eyes, blush and a smile."""
    r = max(8.0, float(r))
    eye_dx, eye_y = 0.34 * r, cy - 0.16 * r
    eye_w, eye_h = max(3, round(0.22 * r)), max(4, round(0.28 * r))
    # A short, gentle blink every ~4.5 s: the eyes become happy closed arcs.
    blinking = (t_now % 4.5) < 0.14
    for side in (-1, 1):
        ex = cx + side * eye_dx
        if blinking:
            arc = [(ex + 0.5 * eye_w * math.cos(a), eye_y + 0.05 * r - 0.35 * eye_h * math.sin(a))
                   for a in (math.pi * i / 8 for i in range(9))]
            pygame.draw.lines(screen, (46, 56, 72), False, arc, max(2, round(0.06 * r)))
        else:
            pygame.draw.ellipse(screen, (46, 56, 72),
                                (ex - eye_w / 2, eye_y - eye_h / 2, eye_w, eye_h))
            glint = max(1, round(0.07 * r))
            pygame.draw.circle(screen, (255, 255, 255),
                               (round(ex + 0.25 * eye_w), round(eye_y - 0.2 * eye_h)), glint)
    cheek_w, cheek_h = max(4, round(0.26 * r)), max(3, round(0.15 * r))
    cheeks = pygame.Surface((cheek_w, cheek_h), pygame.SRCALPHA)
    pygame.draw.ellipse(cheeks, (255, 138, 160, 130), cheeks.get_rect())
    for side in (-1, 1):
        screen.blit(cheeks, (round(cx + side * 0.54 * r - cheek_w / 2),
                             round(cy + 0.10 * r - cheek_h / 2)))
    width = max(2, round(0.07 * r))
    points = smile_points(cx, cy, r)
    pygame.draw.lines(screen, (190, 64, 92), False, points, width)
    for end in (points[0], points[-1]):  # rounded ends
        pygame.draw.circle(screen, (190, 64, 92), (round(end[0]), round(end[1])), max(1, width // 2))


def draw_player(screen, x, y, r, t_now):
    glow_r = int(r + 10 + 4 * math.sin(t_now * 3.0))
    pygame.draw.circle(screen, (67, 232, 210), (int(x), int(y)), glow_r)
    pygame.draw.circle(screen, (120, 255, 180), (int(x), int(y)), r + 2)
    pygame.draw.circle(screen, (168, 255, 155), (int(x), int(y)), r - 6)
    draw_happy_face(screen, x, y, r, t_now)


def draw_zen_player(screen, x, pose, t_now):
    """Render a center-anchored breathing response with no travel pressure."""

    cx, cy = int(x), int(pose.y)
    aura = pygame.Surface((pose.aura_radius * 2 + 8, pose.aura_radius * 2 + 8), pygame.SRCALPHA)
    pygame.draw.circle(aura, (214, 251, 235, 72), (pose.aura_radius + 4, pose.aura_radius + 4), pose.aura_radius)
    screen.blit(aura, (cx - pose.aura_radius - 4, cy - pose.aura_radius - 4))
    draw_player(screen, cx, cy, pose.radius, t_now)


def blit_lines(screen, font, text, color, rect, max_lines=2, line_gap=2):
    """Measured wrapping used by cards, overlays, and narrow status panels."""

    lines = fit_text(text, lambda value: font.size(value)[0], rect.width, max_lines)
    for index, line in enumerate(lines):
        screen.blit(font.render(line, True, color), (rect.x, rect.y + index * (font.get_height() + line_gap)))


def calibration_metric(metrics, key, digits=2):
    value = metrics.get(key)
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def fit_check_decision(runtime):
    hard_min_span = None
    if runtime.controller is not None:
        hard_min_span = getattr(runtime.controller.limits, "hard_min_span", None)
    return assess_fit_check(runtime.snapshot, runtime.mode, hard_min_span)


def pattern_row_copy(schedule: CueSchedule, options) -> tuple[str, str, str]:
    """(name, pattern, length / scoring) for one row of the pattern list."""
    name, _, pattern = schedule.label.partition(" · ")
    if schedule.is_technique:
        total = round(schedule.total_s)
        length = f"{schedule.cycles} cycles · {total // 60}:{total % 60:02d}"
    else:
        length = session_length_label(options.session_duration_s)
    if not schedule.scored:
        scoring = "practice, no score"
    elif schedule.is_technique:
        scoring = f"scored · {options.difficulty.name}"
    else:
        scoring = "scored"
    return name, pattern, f"{length} · {scoring}"


def draw_pattern_list(screen, layout, font, font_small, font_big, font_title, setup, options):
    """Challenge pattern list: one row per breathing pattern, cursor on the selected one."""
    schedules = [setup.schedule_at(index) for index in range(len(setup.schedules))]
    selected, pacer = setup.index, setup.pacer
    w, h = screen.get_size()
    title = font_big.render("Challenge · choose a breathing pattern", True, (255, 244, 210))
    top = layout.safe[1] + (8 if layout.compact else 30)
    screen.blit(title, (w // 2 - title.get_width() // 2, top))

    footer = pygame.Rect(layout.menu_footer)
    panel_w = min(w - layout.safe[0] * 4, round(980 * max(1.0, min(w / 1280.0, h / 720.0))))
    panel = pygame.Rect(0, 0, panel_w, footer.y - top - title.get_height() - 24)
    panel.midtop = (w // 2, top + title.get_height() + 14)
    pygame.draw.rect(screen, (250, 240, 213), panel, border_radius=24)

    describe_h = font_small.get_height() * 2 + 18
    row_area = panel.h - describe_h - 24
    row_h = max(font.get_height() + 10, min(round(row_area / len(schedules)), font.get_height() * 2))
    pad = 18
    rows = [pattern_row_copy(schedule, options) for schedule in schedules]
    # Columns from measured text, so they never overlap at any window size.
    name_x = pad + 16
    pattern_x = name_x + max(font.size(name)[0] for name, _, _ in rows) + 3 * pad
    for index, schedule in enumerate(schedules):
        row = pygame.Rect(panel.x + 12, panel.y + 12 + index * row_h, panel.w - 24, row_h - 6)
        name, pattern, length = rows[index]
        chosen = index == selected
        if chosen:
            pygame.draw.rect(screen, (255, 208, 106), row, border_radius=14)
            pygame.draw.rect(screen, (190, 120, 40), row, 2, border_radius=14)
        colour = (60, 44, 24) if chosen else (92, 76, 52)
        name_surface = font.render(name, True, colour)
        pattern_surface = font_small.render(pattern, True, colour)
        length_surface = font_small.render(length, True, colour)
        cy = row.centery
        if chosen:  # cursor (the menu font has no arrow glyphs)
            size = max(5, font.get_height() // 4)
            pygame.draw.polygon(screen, colour, [(row.x + 12, cy - size), (row.x + 12, cy + size),
                                                 (row.x + 12 + int(size * 1.6), cy)])
        screen.blit(name_surface, (row.x + name_x, cy - name_surface.get_height() // 2))
        screen.blit(pattern_surface, (row.x + pattern_x, cy - pattern_surface.get_height() // 2))
        screen.blit(length_surface, (row.right - length_surface.get_width() - pad, cy - length_surface.get_height() // 2))

    description = SCHEDULE_DESCRIPTIONS.get(schedules[selected].key, "")
    if setup.cue_only:
        description += " CUE ONLY condition: the cue without the game."
    elif pacer:
        description += " PACER condition: the character follows the cue."
    blit_lines(screen, font_small, description, (92, 76, 52),
               pygame.Rect(panel.x + pad + 12, panel.bottom - describe_h - 6, panel.w - 2 * pad - 24, describe_h), 2)

    keys_copy = "P / Up / Down choose   Enter settings and start   Esc back"
    keys_surface = font_small.render(keys_copy, True, (235, 242, 252))
    screen.blit(keys_surface, (footer.centerx - keys_surface.get_width() // 2, footer.y))


def draw_challenge_setup(screen, layout, font, font_small, font_big, setup):
    """Settings page of the chosen pattern: Up / Down row, Left / Right value, Enter start."""
    w, h = screen.get_size()
    schedule = setup.schedule
    name, _, pattern = schedule.label.partition(" · ")
    title = font_big.render(f"{name} · {pattern}", True, (255, 244, 210))
    top = layout.safe[1] + (8 if layout.compact else 30)
    screen.blit(title, (w // 2 - title.get_width() // 2, top))

    footer = pygame.Rect(layout.menu_footer)
    grow = max(1.0, min(w / 1280.0, h / 720.0))
    panel = pygame.Rect(0, 0, min(w - layout.safe[0] * 4, round(860 * grow)),
                        footer.y - top - title.get_height() - 24)
    panel.midtop = (w // 2, top + title.get_height() + 14)
    pygame.draw.rect(screen, (250, 240, 213), panel, border_radius=24)
    pad = round(22 * grow)

    description = SCHEDULE_DESCRIPTIONS.get(schedule.key, "")
    blit_lines(screen, font_small, description, (92, 76, 52),
               pygame.Rect(panel.x + pad, panel.y + pad, panel.w - 2 * pad, font_small.get_height() * 2 + 6), 2)

    rows = setup.rows()
    selected = rows.index(setup.current_row)
    copies = [setup.row_copy(row) for row in rows]
    label_w = max(font.size(label)[0] for label, _, _ in copies)
    value_w = max(font.size(f"<  {value}  >")[0] for _, value, _ in copies if value)
    row_top = panel.y + pad + font_small.get_height() * 2 + 18
    row_h = min(round(font.get_height() * 1.9), max(font.get_height() + 10, (panel.bottom - pad - row_top) // len(rows)))
    for index, (row_key, (label, value, note)) in enumerate(zip(rows, copies)):
        rect = pygame.Rect(panel.x + 12, row_top + index * row_h, panel.w - 24, row_h - 6)
        chosen = index == selected
        if chosen:
            pygame.draw.rect(screen, (255, 208, 106), rect, border_radius=14)
            pygame.draw.rect(screen, (190, 120, 40), rect, 2, border_radius=14)
        colour = (60, 44, 24) if chosen else (92, 76, 52)
        cy = rect.centery
        if row_key == "start":
            start = font.render("Start  (Enter)", True, colour)
            screen.blit(start, (rect.centerx - start.get_width() // 2, cy - start.get_height() // 2))
            continue
        label_surface = font.render(label, True, colour)
        screen.blit(label_surface, (rect.x + pad, cy - label_surface.get_height() // 2))
        value_text = f"<  {value}  >" if chosen else value
        value_surface = font.render(value_text, True, colour)
        value_x = rect.x + pad + label_w + 2 * pad
        screen.blit(value_surface, (value_x + (value_w - value_surface.get_width()) // 2, cy - value_surface.get_height() // 2))
        note_surface = font_small.render(note, True, colour)
        screen.blit(note_surface, (rect.right - note_surface.get_width() - pad, cy - note_surface.get_height() // 2))

    keys_copy = "Up / Down select   Left / Right change   Enter start   Esc back to the list"
    keys_surface = font_small.render(keys_copy, True, (235, 242, 252))
    screen.blit(keys_surface, (footer.centerx - keys_surface.get_width() // 2, footer.y))


def draw_calibration_panel(screen, layout, font, font_small, font_big, runtime):
    """Render controller-owned state without deriving signal decisions in the UI."""

    w, h = screen.get_size()
    ui_scale = max(1.0, min(w / 1280.0, h / 720.0))
    panel_w = min(round(820 * ui_scale), w - layout.safe[0] * 4)
    panel_h = min(340 if layout.compact else round(390 * ui_scale), h - layout.safe[1] * 4)
    panel = pygame.Rect((w - panel_w) // 2, (h - panel_h) // 2, panel_w, panel_h)
    pygame.draw.rect(screen, (250, 240, 213), panel, border_radius=22)
    pad = 24 if layout.compact else 30

    if runtime.mode == "SIMULATION_UNAVAILABLE":
        heading = font_big.render("Fit Check · unavailable", True, (82, 64, 44))
        screen.blit(heading, (panel.centerx - heading.get_width() // 2, panel.y + 16))
        y = panel.y + 28 + heading.get_height()
        blit_lines(
            screen, font, "Keyboard simulation does not create calibration samples.",
            (82, 64, 44), pygame.Rect(panel.x + pad, y, panel.w - pad * 2, 54), 2,
        )
        blit_lines(
            screen, font_small,
            "Connect the serial sensor, then leave and re-enter Fit Check. It uses only received raw packets.",
            (102, 79, 57), pygame.Rect(panel.x + pad, y + 62, panel.w - pad * 2, 58), 3,
        )
        hint = font_small.render("Esc back", True, (90, 70, 50))
        screen.blit(hint, (panel.centerx - hint.get_width() // 2, panel.bottom - hint.get_height() - 14))
        return None

    snapshot = runtime.snapshot
    live_label = "LIVE" if runtime.live else "waiting for serial"
    heading = font_big.render(f"Fit Check · {live_label}", True, (82, 64, 44))
    screen.blit(heading, (panel.centerx - heading.get_width() // 2, panel.y + 12))
    redo = draw_redo_button(screen, font_small, panel, pad)
    if snapshot is None:
        blit_lines(screen, font, "Waiting for controller state…", (82, 64, 44),
                   pygame.Rect(panel.x + pad, panel.y + 70, panel.w - pad * 2, 48), 2)
        return redo

    total = FIT_CHECK_MAX_S
    progress = clamp(snapshot.elapsed_s / total, 0.0, 1.0)
    bar = pygame.Rect(panel.x + pad, panel.y + 18 + heading.get_height(), panel.w - pad * 2, 12)
    pygame.draw.rect(screen, (214, 205, 177), bar, border_radius=6)
    pygame.draw.rect(screen, (91, 185, 158), (bar.x, bar.y, round(bar.w * progress), bar.h), border_radius=6)

    y = bar.bottom + 8
    decision = fit_check_decision(runtime)
    stage = font.render(f"{snapshot.stage}  ·  {decision.state}", True, (82, 64, 44))
    screen.blit(stage, (panel.x + pad, y))
    timing = font_small.render(
        f"Elapsed {min(snapshot.elapsed_s, FIT_CHECK_MAX_S):.1f}s / {FIT_CHECK_MAX_S:.0f}s maximum",
        True, (102, 79, 57),
    )
    screen.blit(timing, (panel.right - pad - timing.get_width(), y + 2))
    y += stage.get_height() + 7

    if snapshot.next_cue is None:
        next_copy = "Next cue: none"
    else:
        next_copy = f"Next cue: {snapshot.next_cue.event} in {max(0.0, snapshot.next_cue.due_in_s):.1f}s"
    reasons = ", ".join(snapshot.reasons) if snapshot.reasons else "none"
    blit_lines(screen, font_small, next_copy, (90, 70, 50),
               pygame.Rect(panel.x + pad, y, panel.w - pad * 2, 28), 1)
    y += font_small.get_height() + 4
    blit_lines(screen, font_small, f"Reasons: {reasons}", (90, 70, 50),
               pygame.Rect(panel.x + pad, y, panel.w - pad * 2, 42), 2)
    y += font_small.get_height() * 2 + 7

    metrics = snapshot.quality_metrics
    metric_copy = (
        f"Span {calibration_metric(metrics, 'robust_span')}   "
        f"SNR {calibration_metric(metrics, 'snr')}   "
        f"Drift {calibration_metric(metrics, 'drift_ratio')}   "
        f"Missing {calibration_metric(metrics, 'input_missing_fraction', 3)}"
    )
    blit_lines(screen, font_small, metric_copy, (70, 91, 78),
               pygame.Rect(panel.x + pad, y, panel.w - pad * 2, 38), 2)

    if decision.state == "PASS":
        action = "Fit check passed. Enter returns to scored play with the fitted phase adapter."
    elif decision.state == "SOFT_WARNING":
        action = (
            "Drift/SNR/polarity is unverified. Press C to continue with population defaults: "
            "timing and breath turns are shown; the log marks the Fit Check as uncertain."
        )
    elif decision.state == "HARD_BLOCK":
        action = (
            "Fit check blocked by disconnection, saturation, missing dynamic range, or severe data loss. "
            "Check the belt / cable, then press Redo (R) to run Fit Check again."
        )
    else:
        action = "About 40 s fit check: rest, follow the tones (inhale first), then breathe freely."
    action_y = min(panel.bottom - font_small.get_height() * 3 - 18, y + font_small.get_height() + 12)
    blit_lines(screen, font_small, action, (102, 79, 57),
               pygame.Rect(panel.x + pad, action_y, panel.w - pad * 2, 48), 2)
    if decision.state == "PASS":
        hint_text = "Enter scored play · R redo · Esc cancel"
    elif decision.can_continue_observation:
        hint_text = "C continue (Fit Check uncertain) · R redo · Esc cancel"
    else:
        hint_text = "R redo · Esc cancel"
    hint = font_small.render(hint_text, True, (90, 70, 50))
    screen.blit(hint, (panel.centerx - hint.get_width() // 2, panel.bottom - hint.get_height() - 10))
    return redo


def draw_redo_button(screen, font_small, panel, pad):
    """The Fit Check Redo button (circular arrow) at the panel's top right; returns its rect."""
    label = font_small.render("Redo", True, (82, 64, 44))
    size = max(28, label.get_height() + 12)
    button = pygame.Rect(0, 0, size + 10 + label.get_width() + 14, size)
    button.topright = (panel.right - pad // 2, panel.y + 10)
    pygame.draw.rect(screen, (233, 219, 186), button, border_radius=size // 2)
    pygame.draw.rect(screen, (150, 124, 92), button, width=2, border_radius=size // 2)
    centre = (button.x + 6 + size // 2, button.centery)
    radius = size // 2 - 6
    arc = pygame.Rect(0, 0, radius * 2, radius * 2)
    arc.center = centre
    pygame.draw.arc(screen, (82, 64, 44), arc, math.radians(60), math.radians(360), 3)
    tip = (centre[0] + radius * math.cos(math.radians(60)), centre[1] - radius * math.sin(math.radians(60)))
    pygame.draw.polygon(screen, (82, 64, 44), [(tip[0] + 5, tip[1] - 4), (tip[0] - 4, tip[1] - 5),
                                                (tip[0] + 1, tip[1] + 5)])
    screen.blit(label, (centre[0] + radius + 10, button.centery - label.get_height() // 2))
    return button


def draw_obstacle(screen, rect):
    x, y, w, h = rect
    pygame.draw.rect(screen, (56, 83, 168), (int(x), int(y), int(w), int(h)), border_radius=14)
    eye_y = int(y + h * 0.35)
    pygame.draw.circle(screen, (255, 255, 255), (int(x + w * 0.35), eye_y), 7)
    pygame.draw.circle(screen, (255, 255, 255), (int(x + w * 0.60), eye_y + 2), 7)
    pygame.draw.circle(screen, (20, 28, 52), (int(x + w * 0.35), eye_y), 4)
    pygame.draw.circle(screen, (20, 28, 52), (int(x + w * 0.60), eye_y + 2), 4)


def draw_challenge_route(screen, run, play_top, play_bottom):
    """Show a long, smooth preview and gates outside its reachable corridor."""

    span = play_bottom - play_top
    horizon_s = 4.5
    samples = []
    upper = []
    lower = []
    for step in range(46):
        ahead = step * horizon_s / 45
        route_time = min(run.duration_s, route_time_at_character(run.active_time, ROUTE_DELAY_S) + ahead)
        x = run.player_x + ahead * run.scroll_speed
        center = path_center_at(run.path, route_time)
        y = play_top + center * span
        half = run.corridor_half_width * span
        samples.append((x, y))
        upper.append((x, max(play_top, y - half)))
        lower.append((x, min(play_bottom, y + half)))
    corridor = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    pygame.draw.polygon(corridor, (190, 245, 219, 42), upper + list(reversed(lower)))
    screen.blit(corridor, (0, 0))
    if len(samples) > 1:
        pygame.draw.lines(screen, (221, 249, 224), False, samples, 3)

    gate_width = 28
    for gate in run.gates:
        x = run.player_x + (gate.time_s - route_time_at_character(run.active_time, ROUTE_DELAY_S)) * run.scroll_speed
        if x < -gate_width or x > screen.get_width() + gate_width:
            continue
        top_segment, bottom_segment = gate_segments(gate)
        top_end = play_top + top_segment[1] * span
        bottom_start = play_top + bottom_segment[0] * span
        if top_end > play_top:
            draw_obstacle(screen, (x, play_top, gate_width, top_end - play_top))
        if bottom_start < play_bottom:
            draw_obstacle(screen, (x, bottom_start, gate_width, play_bottom - bottom_start))


def draw_bubble_hint(screen, font, x, y, text, safe_bounds):
    txt = font.render(text, True, (66, 58, 42))
    pad_x = 14
    pad_y = 10
    bw = txt.get_width() + pad_x * 2
    bh = txt.get_height() + pad_y * 2
    x, y = clamp_overlay_position(x, y, bw, bh + 12, safe_bounds)
    rect = pygame.Rect(int(x), int(y), bw, bh)
    pygame.draw.rect(screen, (253, 244, 220), rect, border_radius=18)
    pygame.draw.polygon(
        screen,
        (253, 244, 220),
        [(rect.left + 24, rect.bottom - 2), (rect.left + 38, rect.bottom - 2), (rect.left + 22, rect.bottom + 12)],
    )
    screen.blit(txt, (rect.x + pad_x, rect.y + pad_y))


def build_challenge_run(level_idx, w, h, options: ChallengeOptions | None = None):
    options = options or ChallengeOptions()
    cfg = LEVELS[level_idx]
    schedule = options.schedule
    if schedule.is_technique:
        # Techniques draw their own depth, holds and constant-flow ramps.
        cycles = schedule.cycles
        shape = route_shape(schedule)
        corridor = technique_corridor(cfg.corridor_half_width, schedule, options.difficulty)
    else:
        # Rhythm presets: whole cycles filling the selected length.
        cycles = run_cycles(schedule.period_s, options.session_duration_s, minimum=len(LEVELS))
        shape = {}
        corridor = cfg.corridor_half_width
    # One target timeline per run (plan M2); a visual stage shows whole cycles
    # of it, so cycle numbers and target time continue across stages.
    timeline = target_timeline(schedule.inhale_s, schedule.hold_s, schedule.exhale_s, cycles)
    stage_cycles = split_cycles(cycles, len(LEVELS))
    cycle_offset = sum(stage_cycles[:level_idx])
    stage_start_s, windows = stage_slice(timeline, cycle_offset + 1, stage_cycles[level_idx])
    cues = [CueWindow(*window) for window in windows]
    session_duration_s = timeline[-1].end_s
    path = build_reachable_path(cues, corridor, **shape)
    control_centre, control_gain = control_mapping(schedule)
    return RunState(
        mode="challenge",
        level_index=level_idx,
        level_name=cfg.name,
        level_desc=cfg.desc,
        scroll_speed=cfg.visual_speed,
        player_x=w * 0.22,
        player_y=h * path[0].center_y,
        intro_timer=0.0,
        preview_timer=4.0,
        cues=cues,
        path=path,
        gates=build_gates(cues, corridor, cfg.gate_interval_s, **shape),
        duration_s=timeline_duration(cues),
        corridor_half_width=corridor,
        schedule_label=options.schedule.label,
        schedule_bpm=options.schedule.breaths_per_minute,
        schedule_slow_opt_in=options.schedule.slow_opt_in,
        schedule_key=schedule.key,
        schedule_cycles=schedule.cycles,
        scored=schedule.scored,
        difficulty_key=options.difficulty.key if schedule.is_technique else "",
        control_centre=control_centre,
        control_gain=control_gain,
        session_duration_s=session_duration_s,
        session=RunSession(0, schedule.key, timeline, plan=TargetPlan(
            schedule.key, schedule.inhale_s, schedule.hold_s, schedule.exhale_s, cycles,
            practice=not schedule.scored)),
        stage_start_s=stage_start_s,
    )


def carry_challenge_metrics(source: RunState, destination: RunState):
    """A visual stage hands the run on: run id and the run-wide session (timeline, sources, evidence)."""
    destination.run_id = source.run_id
    destination.session = source.session


def selected_phase(state: BreathState, use_stable_phase: bool) -> int:
    if use_stable_phase and state.stable_available and state.stable_phase in (0, 1, 2):
        return state.stable_phase
    return state.firmware_phase


def shown_character_y(run, ceiling_y: float, floor_y: float) -> float:
    """Height the character is drawn at.

    In the pacer condition the character follows the route as drawn (cue time
    minus ROUTE_DELAY_S, where an on-time breather's character is); ``player_y``
    keeps the breath-driven height, which is what is scored and logged.
    """
    if run.pacer and run.mode == "challenge" and run.path:
        y = ceiling_y + path_center_at(run.path, route_time_at_character(run.active_time, ROUTE_DELAY_S)) * (floor_y - ceiling_y)
        return clamp(y, ceiling_y + run.player_r, floor_y - run.player_r)
    return run.player_y


# Feedback filters kept by measurement (tools/analysis/feedback_filters.py, pilot
# P01-P06, 16 clean segments): added delay of each, with minus without.
FEEDBACK_FILTERS = {
    "median_samples": 3, "median_added_delay_s": 0.10,      # spurious reversals -0.23/turn, frame jerk -30 %
    "fit_window_s": 1.0, "fit_added_delay_s": 0.15,         # reversals -0.7/turn, still -8 pp, jerk -62 %
    "playout_delay_s": 0.13, "playout_added_delay_s": 0.07,  # frame jerk -96 % (10 Hz stutter)
    "cushion_fraction": CUSHION_FRACTION,
}


def amplitude_motion(control: AmplitudeControl, run, dt: float,
                     ceiling_y: float, floor_y: float) -> VerticalMotion:
    """Place the character at the breath height (screen-relative, soft cushion at the edges).

    ``run.control_fraction_raw`` keeps the uncompressed playfield height for the log.
    """
    # Techniques stretch the movement to their route (depth is visual only).
    control.centre = getattr(run, "control_centre", control.centre)
    control.gain = getattr(run, "control_gain", control.gain)
    fraction = control.step(dt, time.monotonic())
    if fraction is None:
        return VerticalMotion(run.player_y, 0.0)
    run.control_fraction_raw = fraction
    lo, hi = ceiling_y + run.player_r, floor_y - run.player_r
    y = cushion(ceiling_y + fraction * (floor_y - ceiling_y), lo, hi, CUSHION_FRACTION * (hi - lo))
    # Position is not smoothed further; only the reported velocity (used for
    # motion-direction logging) is, so 10 Hz sample steps do not read as
    # direction flicker.
    frame_velocity = (y - run.player_y) / max(dt, 1e-6)
    blend = 1.0 - math.exp(-max(0.0, dt) / 0.15)
    return VerticalMotion(y, run.player_vy + (frame_velocity - run.player_vy) * blend)


def study_phase(state: BreathState, use_stable_phase: bool, study_ui_validation: bool) -> int:
    """Never substitute firmware output for the frozen detector in a study run."""
    if study_ui_validation and use_stable_phase:
        if state.stable_available and state.stable_phase in (0, 1, 2):
            return state.stable_phase
        return 2  # internal neutral/abstention; participant UI calls it NEUTRAL
    return selected_phase(state, use_stable_phase)


def _signed(value):
    return "—" if value is None else f"{value:+.2f} s"


def _seconds(value):
    return "—" if value is None else f"{value:.1f} s"


def result_lines(evaluation: dict | None, *, pacer=False, observation=False, keyboard=False) -> list[str]:
    """Results-screen lines; every number is read from ``core.rhythm.evaluate`` output."""
    if keyboard:
        return ["Keyboard input: practice, breathing is not evaluated"]
    if evaluation is None:
        return ["Evaluating the last breaths…"]
    summary, target = evaluation["summary"], evaluation["target"]
    if pacer or observation:
        return ["Timing recorded in the log; not shown in this condition"]
    counted = f"{summary['cycles_evaluated']} of {summary['cycles_planned']} cycles evaluated"
    notes = []
    if summary["cycles_keyboard"]:
        notes.append(f"{summary['cycles_keyboard']} cycles under keyboard input: not evaluated")
    excluded = summary["open_contact_samples"] + summary["spike_samples"]
    if excluded or summary["missing_samples"]:
        notes.append(f"Signal: {summary['open_contact_samples']} open-contact and {summary['spike_samples']} "
                     f"spike samples excluded, {summary['missing_samples']} missing")
    if summary["cycles_over_wear_limit"]:
        notes.append(f"{summary['cycles_over_wear_limit']} cycles after 25 min of wear: re-check the belt")
    if summary["status"] == "insufficient_data":
        return [f"Insufficient data: {counted}",
                f"Valid signal {round(100 * summary['valid_coverage'])} % · interruptions {summary['interruptions']}",
                *notes]
    lines = [("Practice (not scored): " if summary["status"] == "practice" else "") + counted
             + f" · valid signal {round(100 * summary['valid_coverage'])} %",
             f"Breath-in start {_signed(summary['in_onset_error_median_s'])} · "
             f"breath-out start {_signed(summary['ex_onset_error_median_s'])} (median, + = late)",
             f"In→out {_seconds(summary['in_to_ex_median_s'])} (target {target['inhale_s'] + target['hold_s']:.1f} s) · "
             f"out→in {_seconds(summary['ex_to_in_median_s'])} (target {target['exhale_s']:.1f} s)",
             f"Turns matched {summary['transitions_matched']}/{summary['transitions_expected']} · "
             f"missed {summary['transitions_missing']} · extra {summary['transitions_extra']}"]
    if target["hold_s"] > 0:
        lines.append(f"Low-movement time during holds (proxy, not hold accuracy) "
                     f"{_seconds(summary['neutral_proxy_median_s'])} of {target['hold_s']:.1f} s")
    return lines + notes


def run_condition(run) -> str:
    """Study condition of a run, as logged: biofeedback, pacer or cue_only."""
    if run is None:
        return "biofeedback"
    if getattr(run, "cue_only", False):
        return "cue_only"
    return "pacer" if run.pacer else "biofeedback"


def timing_hidden(run) -> bool:
    """Pacer and cue only: timing is evaluated and logged but not shown."""
    return run_condition(run) != "biofeedback"


QUESTIONNAIRE_FILE = Path(__file__).resolve().parent / "questionnaire_url.txt"
QUESTIONNAIRE_FIELDS = ("participant_id", "condition", "pattern", "run_id", "session")


def load_questionnaire_url(value: str | None, path: Path = QUESTIONNAIRE_FILE) -> str:
    """The questionnaire link: --questionnaire-url, else the first line of questionnaire_url.txt."""
    if value:
        return value.strip()
    try:
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    except OSError:
        return ""
    return next((line for line in lines if line and not line.startswith("#")), "")


def questionnaire_link(template: str, **values) -> str:
    """Fill {participant_id} {condition} {pattern} {run_id} {session} (URL-encoded) in a pre-filled form link.

    Google Forms' "Get pre-filled link" percent-encodes the braces
    (%7Bparticipant_id%7D); both spellings are filled.
    """
    link = template
    for name in QUESTIONNAIRE_FIELDS:
        value = quote(str(values.get(name, "")), safe="")
        link = re.sub(r"(?:\{|%7B)" + name + r"(?:\}|%7D)", lambda _match: value, link, flags=re.IGNORECASE)
    return link


def questionnaire_hint(opened) -> str:
    """Results-screen key hint: None = not tried, True = browser opened, False = it did not open."""
    if opened is None:
        return "Q questionnaire"
    return "Q questionnaire (opened)" if opened else "Q questionnaire (browser did not open: Q to retry)"


def breath_lane_shown(run, frame) -> bool:
    """Breath turns are feedback: never in the pacer, cue-only or observation condition, never for keys."""
    return not (timing_hidden(run) or run.observation_mode) and frame.source == Source.SENSOR


def condition_labels(run, frame, belt_connected: bool) -> list[str]:
    """Training-screen labels for what this run measures (plan M4); one chip each."""
    labels = []
    if frame.source == Source.KEYBOARD:
        labels.append("KEYBOARD INPUT · not evaluated · K = belt" if belt_connected
                      else "KEYBOARD INPUT (no belt) · not evaluated")
    if run.mode != "challenge":
        return labels
    if getattr(run, "cue_only", False):
        labels.append("CUE ONLY · no game · timing hidden")
    elif run.pacer:
        labels.append("PACER · character follows the cue · timing hidden")
    elif not run.scored:
        labels.append("PRACTICE · not scored")
    session = run.session
    if (frame.source == Source.SENSOR and session is not None and session.samples
            and session.samples[-1].raw is not None and session.samples[-1].raw >= OPEN_CONTACT_RAW):
        labels.append("OPEN CONTACT · these samples are not evaluated")
    return labels


_STRIP_CUE_COLOURS = {TargetPhase.IN: (124, 196, 235), TargetPhase.HOLD: (236, 214, 150),
                      TargetPhase.EX: (150, 214, 176)}
_STRIP_MARK_COLOURS = {Phase.IN: (124, 196, 235), Phase.EX: (150, 214, 176)}  # as the cue they answer


CUE_WORDS = {1: "Breathe in", 2: "Hold", 0: "Breathe out"}


def draw_cue_only(screen, font, font_big, rect, run, phase, seconds_left: float):
    """Cue-only condition: a plain breathing pacer, no character, route or scenery.

    The circle follows the same target route as the game (larger = fuller),
    so the cue carries the same timing information in all three conditions.
    """
    rect = pygame.Rect(rect)
    # Routes run between heights 0.75 (empty) and 0.25 (full) of the playfield.
    fullness = (0.75 - path_center_at(run.path, run.active_time)) / 0.5 if run.path else 0.5
    word = font_big.render(CUE_WORDS.get(phase, "Breathe out"), True, (246, 247, 238))
    count = font.render(f"{math.ceil(seconds_left)} s", True, (205, 237, 242))
    top = rect.y + 48  # below the condition chips and the start countdown
    bottom = rect.bottom - count.get_height() - 12
    circle_top = top + word.get_height() + 10
    r_max = max(20, min(rect.w, bottom - circle_top) // 2)
    r_min = max(10, r_max // 4)
    radius = round(r_min + clamp(fullness, 0.0, 1.0) * (r_max - r_min))
    centre = (rect.centerx, circle_top + r_max)
    pygame.draw.circle(screen, (52, 84, 124), centre, r_max, 3)
    pygame.draw.circle(screen, {1: (124, 196, 235), 2: (236, 214, 150)}.get(phase, (150, 214, 176)),
                       centre, radius)
    screen.blit(word, (centre[0] - word.get_width() // 2, top))
    screen.blit(count, (centre[0] - count.get_width() // 2, circle_top + 2 * r_max + 6))


def draw_rhythm_strip(screen, font_small, rect, view, show_breath: bool):
    """Two lanes: the cue (upper) and the belt's breath turns (lower); no numbers."""
    x, y, w, h = rect
    pygame.draw.rect(screen, (30, 55, 91), rect, border_radius=10)
    label_w = font_small.size("Breath")[0] + 16
    lane_x, lane_w = x + label_w, max(1, w - label_w - 8)
    lane_h = max(6, (h - 12) // 2)
    cue_y, breath_y = y + 4, y + 8 + lane_h
    for text, top in (("Cue", cue_y), ("Breath", breath_y)):
        surface = font_small.render(text, True, (205, 237, 242))
        screen.blit(surface, (x + 8, top + (lane_h - surface.get_height()) // 2))
    for x0, x1, phase in view.bands:
        left, right = lane_x + round(x0 * lane_w), lane_x + round(x1 * lane_w)
        if right > left:
            pygame.draw.rect(screen, _STRIP_CUE_COLOURS[phase], (left, cue_y, right - left - 1, lane_h))
    pygame.draw.rect(screen, (52, 78, 112), (lane_x, breath_y, lane_w, lane_h))
    if show_breath:
        for mark_x, phase in view.marks:
            mx = lane_x + round(mark_x * lane_w)
            pygame.draw.rect(screen, _STRIP_MARK_COLOURS.get(phase, (220, 220, 220)), (mx - 3, breath_y, 6, lane_h))
    now = lane_x + round(view.now_x * lane_w)
    pygame.draw.line(screen, (255, 244, 214), (now, y + 2), (now, y + h - 2), 2)


def frame_phase_code(state: BreathState, use_stable_phase: bool, study_ui_validation: bool) -> int | None:
    """Phase code of this frame's driving input; None when it gives no phase evidence.

    Keys always give a phase.  In a study recording the frozen detector is the
    only belt phase source; while it has no output the frame has no phase
    (UNKNOWN), which is never turned into NEUTRAL or credited (rules 4 and 6).
    """
    if state.keyboard_active:
        return state.phase
    if study_ui_validation and use_stable_phase and not (
            state.stable_available and state.stable_phase in (0, 1, 2)):
        return None
    return study_phase(state, use_stable_phase, study_ui_validation)


def response_name(phase: int | None) -> str:
    return zen_response_name(phase) if phase is not None else "UNKNOWN"


def build_zen_run(w, h):
    return RunState(
        mode="zen",
        level_name="Zen Mode",
        level_desc="Breathe freely; the character responds without travelling",
        scroll_speed=120.0,
        player_x=w * 0.50,
        player_y=h * 0.52,
        intro_timer=1.2,
    )


def update_breath_input(state, sr, keys, dt, breath_ema, prev_breath_ema, keyboard_override=False):
    """Update the breath state from the belt and, when active, the keyboard.

    With ``keyboard_override`` the keys drive the game while the belt keeps
    being read: its packets are still logged and its frozen detector keeps
    running, but nothing it reports moves the character.  Keys drive the game
    only by explicit choice or when no belt is configured: a belt that stops
    delivering is missing input (``using_serial`` False), never keyboard input,
    and the last belt phase is left untouched (plan rule 6).
    """
    if sr is not None:
        sr.poll()
        if sr.is_alive():
            state.using_serial = True
            if sr.latest_breath is not None:
                breath_ema = (1 - 0.2) * breath_ema + 0.2 * sr.latest_breath
            if sr.latest_phase in (0, 1, 2):
                state.phase = sr.latest_phase
                state.firmware_phase = sr.latest_phase
            else:
                slope = breath_ema - prev_breath_ema
                if abs(slope) < 0.002:
                    state.phase = 2
                elif slope > 0:
                    state.phase = 1
                else:
                    state.phase = 0
            state.stable_phase = sr.latest_stable_phase
            state.confidence = sr.latest_confidence
            state.confidence_ok = sr.latest_confidence_ok
            state.stable_available = sr.stable_available
            state.stable_unavailable_reason = sr.stable_unavailable_reason or "unavailable"
        else:
            state.using_serial = False

    state.keyboard_active = keyboard_override or sr is None
    if state.keyboard_active:
        level = state.keyboard_level
        if keys[pygame.K_SPACE] or keys[pygame.K_w] or keys[pygame.K_UP]:
            state.phase = 1
            level = min(1.0, level + 0.9 * dt)
        elif keys[pygame.K_LSHIFT] or keys[pygame.K_s]:
            state.phase = 2
            level += (0.5 - level) * min(1.0, 1.8 * dt)
        else:
            state.phase = 0
            level = max(0.0, level - 0.9 * dt)
        state.keyboard_level = level
        breath_ema = level
        if not state.using_serial:
            state.firmware_phase = state.phase
            state.stable_available = False
            state.stable_unavailable_reason = "keyboard input"

    state.slope = breath_ema - prev_breath_ema
    state.breath = breath_ema
    return breath_ema


def parse_display_size(value: str):
    match = re.fullmatch(r"(\d+)[xX](\d+)", value.strip())
    if not match:
        raise argparse.ArgumentTypeError("size must look like 1280x720")
    width, height = map(int, match.groups())
    if width < 800 or height < 450:
        raise argparse.ArgumentTypeError("minimum supported size is 800x450")
    return width, height


def parse_percent(value: str):
    try:
        percent = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("preload percent must be a number") from exc
    if not 0.0 <= percent <= 100.0:
        raise argparse.ArgumentTypeError("preload percent must be between 0 and 100")
    return percent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=str, default=None, help="Serial port, e.g. COM3")
    ap.add_argument("--baud", type=int, default=9600)
    ap.add_argument("--size", type=parse_display_size, default=(1024, 576))
    ap.add_argument("--screenshot", type=Path, help="Render one deterministic frame to PNG and exit")
    ap.add_argument("--screen", choices=("menu", "select", "setup", "zen", "challenge", "initialization", "result"), default="menu")
    ap.add_argument("--diagnostics", action="store_true", help="Open the F3 diagnostics overlay")
    ap.add_argument("--silent", action="store_true", help="Disable guided setup tones")
    ap.add_argument("--cue-profile", choices=tuple(item.key for item in SCHEDULE_PRESETS), default="gentle")
    ap.add_argument("--manual-patterns", action="store_true",
                    help="Recording session: Fit Check and the frozen detector as in --study-ui-validation, "
                         "then choose every Challenge pattern yourself; returns to the list after each run")
    ap.add_argument("--keyboard-input", action="store_true",
                    help="Start with keyboard breathing even if the belt is connected (toggle with K); the belt is still logged")
    ap.add_argument("--condition", choices=CONDITIONS, default="biofeedback",
                    help="pacer: Challenge character follows the cue; cue_only: the cue without the game "
                         "(control conditions); the belt is still evaluated and logged")
    ap.add_argument("--route-delay", type=float, default=DEFAULT_ROUTE_DELAY_S,
                    help=f"Seconds the route and gates are drawn after cue time (default {DEFAULT_ROUTE_DELAY_S}); "
                         "smaller moves the route earlier. Display only; logged per run")
    ap.add_argument("--questionnaire-url", default=None,
                    help="Questionnaire link opened with Q on the results screen (default: first line of "
                         "questionnaire_url.txt); {participant_id} {condition} {pattern} {run_id} {session} "
                         "are filled in")
    ap.add_argument("--difficulty", choices=tuple(item.key for item in DIFFICULTIES), default="normal",
                    help="Breathing techniques: drawn route width only (the evaluation is the same)")
    ap.add_argument("--duration", type=int, choices=RHYTHM_DURATIONS_S, default=180,
                    help="Natural / Gentle session length in seconds")
    ap.add_argument("--cycles", type=int, default=0,
                    help="Breathing techniques: number of cycles (0 = the technique's default)")
    ap.add_argument("--participant-id", default="anonymous", help="Anonymous study code only; do not enter a name")
    ap.add_argument("--wear-id", default="", help="Optional anonymous wear/fit code")
    ap.add_argument("--preload-percent", type=parse_percent, default=None, help="Recorded belt preload, 0-100")
    ap.add_argument("--session-note", default="", help="Non-identifying session note; do not enter PII")
    ap.add_argument("--log-dir", type=Path, default=Path("logs"), help="Session CSV/summary output directory")
    ap.add_argument(
        "--study-ui-validation", action="store_true",
        help="Run Fit Check, Challenge, then timed Zen with research logging",
    )
    ap.add_argument("--zen-duration", type=float, default=45.0,
                    help="Zen seconds in --study-ui-validation mode")
    ap.add_argument(
        "--control", choices=("amplitude",), default="amplitude",
        help="Character control: the height follows the breath signal (phase-velocity control "
             "was removed, plan M5; keys still move the character as practice)",
    )
    ap.add_argument(
        "--telemetry-port", type=int, default=0,
        help=f"Send each sample to 127.0.0.1:<port> for tools/live_monitor.py "
             f"(0 = off; monitor default {TELEMETRY_DEFAULT_PORT})",
    )
    ap.add_argument("--control-fit-window", type=float, default=1.0,
                    help="Line-fit window in seconds for --control amplitude "
                         "(longer = smoother, slower; 0 = median only)")
    ap.add_argument("--control-smoothing", type=float, default=0.0,
                    help="Extra display smoothing in seconds for --control amplitude (e.g. 0.15)")
    args = ap.parse_args()
    if not 0.0 <= args.route_delay <= 1.5:
        ap.error("--route-delay must be between 0 and 1.5 s")
    global ROUTE_DELAY_S
    ROUTE_DELAY_S = args.route_delay
    if args.zen_duration <= 0:
        ap.error("--zen-duration must be positive")
    if not 0.0 <= args.control_fit_window <= 3.0:
        ap.error("--control-fit-window must be between 0 and 3 s")
    if args.manual_patterns:
        args.study_ui_validation = True  # same recording: Fit Check first, frozen detector
    if not 0.0 <= args.control_smoothing <= 1.0:
        ap.error("--control-smoothing must be between 0 and 1 s")
    control_metadata = {
        "control_mode": args.control,
        "control_median_samples": FEEDBACK_FILTERS["median_samples"],
        "control_fit_window_s": args.control_fit_window,
        "control_playout_delay_s": FEEDBACK_FILTERS["playout_delay_s"],
        "control_smoothing_s": args.control_smoothing,
        "control_filters": FEEDBACK_FILTERS,
        "condition": args.condition,
        "cue_profile": args.cue_profile,
        "difficulty": args.difficulty,
    }

    session_log = None
    if not args.screenshot:
        session_log = SessionLogger(
            log_dir=args.log_dir,
            participant_id=args.participant_id,
            wear_id=args.wear_id,
            preload_percent=args.preload_percent,
            session_note=args.session_note,
            extra_metadata=control_metadata,
        )
        session_log.install_exception_hook()
        session_log.log_event(
            "APP_START", app_state="menu",
            study_ui_validation=args.study_ui_validation,
            frozen_algorithm="pc-stable-v1",
            **control_metadata,
        )

    pygame.init()
    pygame.display.set_caption("Breath Adventure")
    windowed_size = args.size
    display = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)
    screen = display
    w, h = display.get_size()
    is_fullscreen = False
    show_debug = args.diagnostics
    use_stable_phase = False
    keyboard_override = args.keyboard_input
    clock = pygame.time.Clock()

    sr = None
    if args.port:
        try:
            sr = SerialReader(args.port, baud=args.baud)
        except Exception as e:
            print(f"[WARN] Serial disabled: {e}", file=sys.stderr)
            if session_log is not None:
                session_log.log_event("SERIAL_ERROR", app_state="menu", error=type(e).__name__)
            sr = None
    telemetry = TelemetrySender(args.telemetry_port) if args.telemetry_port else None
    amp_control = AmplitudeControl(median_samples=FEEDBACK_FILTERS["median_samples"],
                                   smoothing_s=args.control_smoothing, fit_window_s=args.control_fit_window,
                                   delay_s=FEEDBACK_FILTERS["playout_delay_s"])
    latency_meter = LatencyMeter(display_smoothing_s=args.control_smoothing)
    font_cache: dict = {}        # (body, small, big, title sizes) -> fonts
    background_cache: dict = {}  # (window size, colours) -> gradient surface
    if sr is not None and amp_control is not None:
        sr.amplitude_listener = amp_control.push
    zen_amp_response = ZenAmplitudeResponse() if amp_control is not None else None

    state = BreathState()
    breath_ema = 0.0
    prev_breath_ema = 0.0

    app_state = "menu"  # plus challenge, zen, initialization, and result states
    run = None
    final_text = ""
    final_schedule = ""
    result_flags = {}
    calibration_runtime = CalibrationRuntime()
    calibration_sounds = None
    calibration_event_count = 0
    calibration_status = None
    fit_check_started = False
    fit_check_closed = False
    fit_check_redo_rect = None  # screen rect of the Fit Check Redo button (drawn each frame)
    observation_mode = False

    def submit_calibration_tone(tone_id):
        calibration_sounds.submit(tone_id)
        if session_log is not None:
            session_log.log_event(
                "TONE_DISPATCH", app_state="initialization",
                calibration_stage=(calibration_runtime.snapshot.stage if calibration_runtime.snapshot else ""),
                tone_id=tone_id,
                cue_is_ground_truth=False,
            )

    def sync_calibration_log():
        nonlocal calibration_event_count, calibration_status
        snapshot = calibration_runtime.snapshot
        if snapshot is None or session_log is None:
            return
        events = snapshot.events
        if calibration_event_count > len(events):
            calibration_event_count = 0
        for event_time, event_name in events[calibration_event_count:]:
            if event_name.startswith(("EXHALE_START", "INHALE_START")) or event_name in (
                "FREE_BREATH_START", "POST_REST_START", "END_CUE", "SERIAL_DISCONNECTED"
            ):
                calibration_target = (
                    "EXHALE" if event_name.startswith("EXHALE_START") else
                    "INHALE" if event_name.startswith("INHALE_START") else
                    "FREE" if event_name == "FREE_BREATH_START" else ""
                )
                session_log.log_event(
                    event_name, timestamp=event_time, app_state="initialization",
                    calibration_stage=snapshot.stage,
                    calibration_status=snapshot.status,
                    target_phase=calibration_target,
                    cue_is_ground_truth=False,
                )
        calibration_event_count = len(events)
        if snapshot.status != calibration_status:
            calibration_status = snapshot.status
            if snapshot.status in ("PASS", "PASS_EARLY", "EXTEND", "FAIL_REWEAR"):
                session_log.log_event(
                    snapshot.status, app_state="initialization",
                    calibration_stage=snapshot.stage,
                    calibration_status=snapshot.status,
                    reasons=list(snapshot.reasons),
                    # Per attempt (a redo installs a new adapter): the analysis replay reads these.
                    adapter_parameters=(snapshot.adapter_calibration.to_kwargs()
                                        if snapshot.adapter_calibration is not None else None),
                )
                session_log.set_calibration_result(snapshot)

    def start_calibration(retry=False):
        """Start Fit Check.  Entering it again only shows the last attempt; a redo
        (R or the Redo button) starts a fresh attempt.  The adapter of an earlier
        pass stays installed until the new attempt passes."""
        nonlocal calibration_sounds, calibration_event_count, calibration_status
        nonlocal fit_check_started, fit_check_closed
        if fit_check_started and not retry:
            return False
        if fit_check_started:
            previous = calibration_runtime.snapshot
            connected = sr.is_alive() if sr is not None else False
            reopened = None
            if sr is not None and not connected and hasattr(sr, "reopen"):
                reopened = sr.reopen()  # a lost connection: reopen the port before the new attempt
            if (not fit_check_closed and calibration_runtime.controller is not None and previous is not None
                    and previous.status not in ("PASS", "PASS_EARLY", "FAIL_REWEAR", "CANCELLED")):
                calibration_runtime.cancel()
            sync_calibration_log()
            if session_log is not None:
                session_log.log_event(
                    "FIT_CHECK_REDO", app_state="initialization",
                    previous_status=previous.status if previous is not None else "",
                    serial_connected=connected, port_reopened=reopened,
                )
        fit_check_started = True
        fit_check_closed = False
        if session_log is not None:
            session_log.log_event("FIT_CHECK_START", app_state="initialization")
        tone_submit = None
        if sr is not None:
            if calibration_sounds is None:
                calibration_sounds = SoundWorker(enabled=not args.silent)
                calibration_sounds.start()
            tone_submit = submit_calibration_tone
        calibration_event_count = 0
        calibration_status = None
        calibration_runtime.start(sr, tone_submit=tone_submit)
        sync_calibration_log()
        return True

    run_counter = [0]

    def prepare_run(new_run):
        if new_run.mode == "challenge" and new_run.level_index == 0:
            run_counter[0] += 1  # a new Challenge run (later stages keep its id)
            new_run.run_id = run_counter[0]
            new_run.session.run_id = run_counter[0]
            detector_config = getattr(getattr(getattr(sr, "phase_ab", None), "detector", None), "config", None)
            new_run.session.raw_increase_is_inhale = bool(getattr(detector_config, "raw_increase_is_inhale", False))
            new_run.session.wear_start_s = getattr(sr, "first_host_s", None)
        new_run.observation_mode = observation_mode
        new_run.pacer = setup.pacer and new_run.mode == "challenge"
        new_run.cue_only = setup.cue_only and new_run.mode == "challenge"
        return new_run
    def log_run_event(event_name, run_for_event, **details):
        if session_log is not None:
            session_log.log_event(
                event_name, app_state="challenge", game_mode="challenge",
                challenge_time=run_for_event.active_time, run_id=run_for_event.session.run_id, **details,
            )

    def stop_run_clock(run_for_clock, reason, target_cap_s=None):
        segment = run_for_clock.session.stop_clock(time.monotonic(), reason, target_cap_s)
        if segment is not None:
            log_run_event("RUN_CLOCK_STOP", run_for_clock, host_s=segment.host_end_s,
                          target_time_s=segment.target_start_s + segment.host_end_s - segment.host_start_s,
                          reason=reason)

    pending_evaluations = []  # (session, PC time after which its evidence is complete)
    shown_result = {"run_id": None, "evaluation": None}  # results screen of the last finished run
    questionnaire_url = load_questionnaire_url(args.questionnaire_url)
    questionnaire_run = {"run_id": "", "condition": "", "pattern": "", "opened": None}  # None: not tried yet

    def open_questionnaire():
        """Q on the results screen: the questionnaire for the run just finished, in the browser."""
        session_name = session_log.csv_path.stem if session_log is not None else ""
        participant = session_log.participant_id if session_log is not None else args.participant_id
        link = questionnaire_link(questionnaire_url, participant_id=participant, session=session_name,
                                  **{key: questionnaire_run[key] for key in ("condition", "pattern", "run_id")})
        try:
            opened = bool(webbrowser.open(link))
        except Exception:  # no browser: the results screen says so, the game goes on
            opened = False
        questionnaire_run["opened"] = opened
        if session_log is not None:
            session_log.log_event("QUESTIONNAIRE_OPENED", app_state=app_state, game_mode="challenge",
                                  run_id=questionnaire_run["run_id"], condition=questionnaire_run["condition"],
                                  pattern=questionnaire_run["pattern"], browser_opened=opened)

    def evaluate_run(session_to_evaluate):
        """Evaluate a finished or cancelled run from its evidence (same function as the replay)."""
        result = evaluate(session_to_evaluate.evidence())
        if session_log is not None:
            session_log.log_event("RUN_EVALUATION", app_state=app_state, game_mode="challenge",
                                  run_id=session_to_evaluate.run_id, evaluation=result)
            session_log.set_rhythm_result(result)
        if session_to_evaluate.run_id == shown_result["run_id"]:
            shown_result["evaluation"] = result
        return result

    def cancel_challenge(run_to_cancel):
        """P / Esc during a run: exactly one cancelled record, never complete (plan Section 8)."""
        if run_to_cancel is None or run_to_cancel.mode != "challenge":
            return
        session = run_to_cancel.session
        if session.state in (RunLifecycle.COMPLETE, RunLifecycle.CANCELLED):
            return
        stop_run_clock(run_to_cancel, "cancel")
        session.finish(RunLifecycle.CANCELLED)
        log_run_event("RUN_CANCELLED", run_to_cancel, run_record=session.record())
        evaluate_run(session)  # partial metrics of the cycles played; never "complete"

    # Challenge pattern list; a --cue-profile outside it (slow) is added at the end.
    menu_schedules = list(MENU_SCHEDULES)
    if all(item.key != args.cue_profile for item in menu_schedules):
        menu_schedules.append(next(item for item in SCHEDULE_PRESETS if item.key == args.cue_profile))
    setup = ChallengeSetup(
        menu_schedules,
        index=next(index for index, item in enumerate(menu_schedules) if item.key == args.cue_profile),
        duration_s=args.duration,
        difficulty_index=next(index for index, item in enumerate(DIFFICULTIES) if item.key == args.difficulty),
        condition=args.condition,
    )
    if args.cycles and setup.schedule.is_technique:
        setup.cycles[setup.schedule.key] = args.cycles
    challenge_options = ChallengeOptions(*setup.options())
    if args.screenshot:
        app_state = args.screen
        if app_state == "initialization":
            start_calibration()
        if app_state == "select":
            app_state = "challenge_select"
        if app_state == "setup":
            app_state = "challenge_setup"
        if app_state == "zen":
            run = prepare_run(build_zen_run(w, h))
            run.intro_timer = 0.0
        elif app_state == "challenge":
            run = prepare_run(build_challenge_run(0, w, h, challenge_options))
            run.intro_timer = 0.0
        elif app_state == "result":
            app_state = "challenge_done"
            run = prepare_run(build_challenge_run(len(LEVELS) - 1, w, h, challenge_options))
            run.active_time = run.duration_s
            run.preview_timer = 0.0
            final_text = "Rhythm complete" if run.scored else "Practice complete"
            final_schedule = schedule_summary(run)
    elif args.study_ui_validation:
        app_state = "initialization"
        use_stable_phase = True
        start_calibration()
        if session_log is not None:
            session_log.log_event(
                "STUDY_UI_START", app_state=app_state,
                challenge_duration_s=args.duration,
                zen_duration_s=args.zen_duration,
                frozen_algorithm="pc-stable-v1",
            )

    running = True
    logged_app_state = app_state
    logged_game_mode = run.mode if run is not None else None
    last_logged_packet_sequence = getattr(sr, "packet_sequence", 0) if sr is not None else 0
    last_evidence_sequence = last_logged_packet_sequence
    last_serial_connected = sr.is_alive() if sr is not None else False
    last_challenge_cue = None
    last_detected_phase = None
    last_motion_direction = None
    last_zen_response = None
    last_study_stable_available = None
    frame_timer = FrameTimer()
    while running:
        dt = clock.tick(60) / 1000.0
        frame_timer.begin()
        previous_size = (w, h)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.VIDEORESIZE and not is_fullscreen:
                windowed_size = (max(800, event.w), max(450, event.h))
                display = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)
                screen = display

            if (event.type == pygame.MOUSEBUTTONDOWN and getattr(event, "button", 1) == 1
                    and app_state == "initialization" and fit_check_redo_rect is not None
                    and fit_check_redo_rect.collidepoint(event.pos)):
                start_calibration(retry=True)  # the Redo button, same as R
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_F3:
                    show_debug = not show_debug
                elif event.key == pygame.K_F4:
                    if args.study_ui_validation:
                        if session_log is not None:
                            session_log.log_event(
                                "STUDY_SOURCE_SWITCH_BLOCKED", app_state=app_state,
                                game_mode=(run.mode if run is not None else ""),
                                reason="pc-stable-v1 source is frozen for UI validation",
                            )
                    else:
                        use_stable_phase = not use_stable_phase
                    if session_log is not None and not args.study_ui_validation:
                        session_log.log_event(
                            "F4_SOURCE_SWITCH", app_state=app_state,
                            game_mode=(run.mode if run is not None else ""),
                            selected_source=(
                                "STABLE" if use_stable_phase and state.stable_available else "RAW"
                            ),
                            requested_source="STABLE" if use_stable_phase else "RAW",
                        )
                elif (event.key == pygame.K_k and app_state == "challenge" and run is not None
                      and run.session.state == RunLifecycle.PAUSED_INPUT):
                    # Keys never stand in for a lost belt: recover the belt, or stop with P / Esc.
                    if session_log is not None:
                        session_log.log_event(
                            "INPUT_SOURCE_SWITCH_BLOCKED", app_state=app_state, game_mode="challenge",
                            reason="run interrupted by a belt dropout; resume with the belt",
                        )
                elif event.key == pygame.K_k and app_state != "initialization":
                    keyboard_override = not keyboard_override
                    if session_log is not None:
                        session_log.log_event(
                            "INPUT_SOURCE_SWITCH", app_state=app_state,
                            game_mode=(run.mode if run is not None else ""),
                            input_source="keyboard" if keyboard_override else "belt",
                            belt_connected=state.using_serial,
                        )
                elif event.key == pygame.K_F11:
                    if is_fullscreen:
                        display = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)
                    else:
                        windowed_size = display.get_size()
                        display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                    is_fullscreen = not is_fullscreen
                    screen = display

                if app_state == "menu":
                    if event.key == pygame.K_1:
                        app_state = "challenge_select"
                    elif event.key == pygame.K_2:
                        run = prepare_run(build_zen_run(w, h))
                        app_state = "zen"
                    elif event.key == pygame.K_i:
                        app_state = "initialization"
                        if not fit_check_started:
                            start_calibration()
                    elif event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                elif app_state == "challenge_select":
                    # Pattern list: P / Down next, Up previous, Enter settings, Esc main menu.
                    if event.key in (pygame.K_p, pygame.K_DOWN, pygame.K_UP):
                        setup.move_pattern(-1 if event.key == pygame.K_UP else 1)
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_RIGHT):
                        setup.row = 0
                        app_state = "challenge_setup"
                    elif event.key in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
                        app_state = "menu"
                    challenge_options = ChallengeOptions(*setup.options())
                elif app_state == "challenge_setup":
                    # Settings of the chosen pattern: Up / Down row, Left / Right value,
                    # Enter start, Esc back to the pattern list.
                    if event.key in (pygame.K_UP, pygame.K_DOWN):
                        setup.move_row(-1 if event.key == pygame.K_UP else 1)
                    elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                        setup.change(-1 if event.key == pygame.K_LEFT else 1)
                    elif event.key in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
                        app_state = "challenge_select"
                    challenge_options = ChallengeOptions(*setup.options())
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        run = prepare_run(build_challenge_run(0, w, h, challenge_options))
                        app_state = "challenge"
                elif app_state == "initialization":
                    if event.key == pygame.K_r:
                        start_calibration(retry=True)
                    elif event.key == pygame.K_c and fit_check_decision(calibration_runtime).can_continue_observation:
                        # A soft warning keeps timing and breath turns visible (owner decision
                        # 2026-10-11); evaluation validity comes from the samples, cycle by cycle.
                        observation_mode = False
                        use_stable_phase = True
                        fit_check_closed = True
                        if session_log is not None:
                            session_log.log_event(
                                "FIT_CHECK_OBSERVATION_CONTINUE", app_state="initialization",
                                confidence="LOW_UNVERIFIED", scoring_enabled=True,
                                reasons=list(calibration_runtime.snapshot.reasons),
                            )
                            session_log.set_calibration_result(calibration_runtime.snapshot)
                        app_state = "menu"
                    elif event.key == pygame.K_ESCAPE:
                        if not fit_check_closed:
                            calibration_runtime.cancel()
                        if session_log is not None:
                            session_log.log_event("FIT_CHECK_EXIT", app_state="initialization")
                            session_log.set_calibration_result(calibration_runtime.snapshot)
                        sync_calibration_log()
                        app_state = "menu"
                    elif event.key == pygame.K_RETURN and (
                        fit_check_decision(calibration_runtime).can_continue_scored
                    ):
                        observation_mode = False
                        app_state = "menu"
                elif app_state == "challenge" and event.key in (pygame.K_p, pygame.K_ESCAPE):
                    # Stop the run and go back to the pattern list (logged as cancelled).
                    cancel_challenge(run)
                    app_state = "challenge_select"
                    run = None
                elif (app_state == "challenge" and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER)
                      and run is not None and run.session.can_resume):
                    # Deliberate resume after a dropout: the interrupted cycle
                    # restarts from its beginning (a full cycle boundary).
                    restart_s = run.session.resume()
                    run.active_time = restart_s - run.stage_start_s
                    run.logged_gate_times = {t for t in run.logged_gate_times
                                             if t + ROUTE_DELAY_S < run.active_time}
                    log_run_event("RUN_RESUMED", run, cycle=run.session.interruptions[-1].cycle,
                                  target_time_s=restart_s)
                elif app_state in ("challenge_done", "challenge_fail"):
                    if event.key == pygame.K_q and questionnaire_url:
                        open_questionnaire()
                    if event.key == pygame.K_r:
                        app_state = "menu"
                        run = None
                    if event.key == pygame.K_p:
                        app_state = "challenge_select"
                        run = None
                    if event.key == pygame.K_1:
                        run = prepare_run(build_challenge_run(0, w, h, challenge_options))
                        app_state = "challenge"
                    if event.key == pygame.K_2:
                        run = prepare_run(build_zen_run(w, h))
                        app_state = "zen"
                    if event.key == pygame.K_i:
                        app_state = "initialization"
                        if not fit_check_started:
                            start_calibration()

        w, h = display.get_size()
        layout = responsive_layout(w, h)
        font_sizes = (layout.font_body, layout.font_small, layout.font_big, layout.font_title)
        if font_sizes not in font_cache:  # fonts are created once per window size, not every frame
            font_cache.clear()
            font_cache[font_sizes] = (
                pygame.font.SysFont("trebuchetms", layout.font_body),
                pygame.font.SysFont("trebuchetms", layout.font_small),
                pygame.font.SysFont("trebuchetms", layout.font_big, bold=True),
                pygame.font.SysFont("trebuchetms", layout.font_title, bold=True),
            )
        font, font_small, font_big, font_title = font_cache[font_sizes]
        floor_y = layout.play_safe[3]
        ceiling_y = layout.play_safe[1]
        if run is not None and previous_size != (w, h):
            sx, sy = w / previous_size[0], h / previous_size[1]
            run.player_x *= sx
            run.player_y *= sy

        keys = pygame.key.get_pressed()
        frame_timer.mark("events")
        if app_state in ("challenge", "zen") and keys[pygame.K_ESCAPE]:
            if app_state == "challenge":
                cancel_challenge(run)
            app_state = "challenge_select" if app_state == "challenge" else "menu"
            run = None

        # Always update breath so menu can preview serial signal availability
        breath_ema = update_breath_input(state, sr, keys, dt, breath_ema, prev_breath_ema,
                                         keyboard_override and app_state != "initialization")
        prev_breath_ema = breath_ema
        frame_timer.mark("serial_input")
        serial_connected = sr.is_alive() if sr is not None else False
        if session_log is not None and serial_connected != last_serial_connected:
            session_log.log_event(
                "SERIAL_CONNECTED" if serial_connected else "SERIAL_DISCONNECTED",
                app_state=app_state,
            )
        last_serial_connected = serial_connected
        if app_state == "initialization":
            if not fit_check_closed:
                calibration_runtime.update(sr)
                decision = fit_check_decision(calibration_runtime)
                if (calibration_runtime.snapshot is not None
                        and calibration_runtime.snapshot.elapsed_s >= FIT_CHECK_MAX_S
                        and decision.state in ("SOFT_WARNING", "HARD_BLOCK")):
                    fit_check_closed = True
            sync_calibration_log()
            if args.study_ui_validation:
                decision = fit_check_decision(calibration_runtime)
                if ((decision.can_continue_scored or decision.can_continue_observation)
                        and state.stable_available):
                    # --study-ui-validation is deliberately unscored (its outcomes are mapping,
                    # response timing and participant feedback).  --manual-patterns shows timing
                    # after a pass or a soft warning (owner decision 2026-10-11).
                    observation_mode = not args.manual_patterns
                    use_stable_phase = True
                    fit_check_closed = True
                    if session_log is not None:
                        session_log.log_event(
                            "STUDY_FIT_CHECK_CONTINUE", app_state="initialization",
                            fit_check_state=decision.state,
                            scoring_enabled=not observation_mode,
                            confidence=decision.confidence_label,
                            reasons=list(calibration_runtime.snapshot.reasons),
                            manual_patterns=args.manual_patterns,
                        )
                        session_log.set_calibration_result(calibration_runtime.snapshot)
                    if args.manual_patterns:
                        run = None
                        app_state = "challenge_select"
                    else:
                        run = prepare_run(build_challenge_run(0, w, h, challenge_options))
                        app_state = "challenge"

        frame_timer.mark("fit_check")
        # ---------------- Stage end (decided before this frame's snapshot) ----------------
        # A stage that reached its end last frame hands over to the next stage
        # (or the run result) before anything reads this frame's state.
        if (app_state == "challenge" and run is not None and not run.session.paused
                and run.active_time >= run.duration_s):
            last_stage = run.level_index + 1 >= len(LEVELS)
            stop_run_clock(run, "finish" if last_stage else "stage_end", run.stage_start_s + run.duration_s)
            if not last_stage:
                next_run = prepare_run(build_challenge_run(run.level_index + 1, w, h, challenge_options))
                carry_challenge_metrics(run, next_run)
                run = next_run
            else:
                run.session.finish()
                # Evidence keeps arriving for one matching window after the end
                # (the last exhale's onset), then the run is evaluated.
                plan = run.session.plan
                pending_evaluations.append((run.session, time.monotonic() + 0.5 + matching_window_s(
                    plan.inhale_s, plan.hold_s, plan.exhale_s)))
                run_source_label = run.session.source_label
                shown_result.update(run_id=run.session.run_id, evaluation=None)
                result_flags = dict(pacer=timing_hidden(run), observation=run.observation_mode,
                                    keyboard=run.session.sources_used == {Source.KEYBOARD})
                questionnaire_run.update(run_id=run.run_id, condition=run_condition(run),
                                         pattern=run.schedule_key, opened=None)
                final_text = (
                    "Observation complete" if run.observation_mode else
                    "Session complete" if timing_hidden(run) else
                    "Practice complete" if not run.scored else
                    "Rhythm complete"
                )
                final_schedule = schedule_summary(run)
                if result_flags["keyboard"]:
                    # Keyboard play is practice, never a breath measurement.
                    final_text += " (keyboard input)"
                if session_log is not None:
                    session_log.log_event(
                        "RESULT_SUMMARY", app_state="challenge_done",
                        game_mode="challenge",
                        outcome=final_text,
                        schedule=final_schedule,
                        observation_mode=run.observation_mode,
                        scoring_enabled=not run.observation_mode and run.scored,
                        technique=run.schedule_key,
                        difficulty=run.difficulty_key,
                        condition=run_condition(run),
                        input_source=run_source_label,
                        run_record=run.session.record(),
                        run_id=run.run_id,
                        pattern=run.schedule_label,
                        cycles=run.schedule_cycles,
                        session_duration_s=run.session_duration_s,
                        control=args.control,
                        algorithm_id="pc-stable-v1" if args.study_ui_validation else "selected_input",
                    )
                if args.study_ui_validation and not args.manual_patterns:
                    run = prepare_run(build_zen_run(w, h))
                    run.intro_timer = 0.0
                    app_state = "zen"
                else:
                    app_state = "challenge_done"

        # ---------------- One decision per frame (plan rule 3) ----------------
        input_source, input_validity = resolve_source(state.keyboard_active, sr is not None, state.using_serial)
        study_stable_ok = state.keyboard_active or not args.study_ui_validation or (
            state.stable_available and state.stable_phase in (0, 1, 2)
        )
        phase_code = frame_phase_code(state, use_stable_phase, args.study_ui_validation)
        challenge_session = run.session if app_state == "challenge" and run is not None else None
        run_target_s = run.stage_start_s + run.active_time if challenge_session is not None else None
        if challenge_session is not None:
            source_host_s = time.monotonic()
            if challenge_session.observe_source(input_source, run_target_s, source_host_s):
                log_run_event("INPUT_SOURCE_SEGMENT", run, input_source=input_source.value,
                              target_time_s=run_target_s, host_s=source_host_s)
            if input_validity == Validity.DISCONNECTED:
                interruption = challenge_session.input_lost(run_target_s, source=input_source)
                if interruption is not None:
                    stop_run_clock(run, "pause")
                    log_run_event("RUN_INTERRUPTED", run, cycle=interruption.cycle,
                                  target_time_s=run_target_s, reason=interruption.reason)
            elif input_validity == Validity.VALID and challenge_session.input_restored(input_source):
                log_run_event("SIGNAL_RESTORED", run, cycle=challenge_session.interruptions[-1].cycle,
                              target_time_s=run_target_s, awaiting="deliberate resume (Enter)")
        # The run clock advances once, before the snapshot: gameplay, screen and
        # log all use this frame's target time.
        clock_step = None  # (previous, new) stage time when the target advanced this frame
        if challenge_session is not None and run.intro_timer <= 0 and not challenge_session.paused:
            if run.preview_timer > 0:
                run.preview_timer = max(0.0, run.preview_timer - dt)
            else:
                now_host = time.monotonic()
                if not challenge_session.clock_running:
                    segment = challenge_session.start_clock(now_host, run.stage_start_s + run.active_time)
                    log_run_event("RUN_CLOCK_START", run, host_s=segment.host_start_s,
                                  target_time_s=segment.target_start_s)
                previous_active_time = run.active_time
                # Target time follows the PC clock from the segment start, so
                # it does not depend on the frame rate.
                run.active_time = min(run.duration_s, max(
                    previous_active_time, challenge_session.target_at(now_host) - run.stage_start_s))
                challenge_session.advance(run.active_time - previous_active_time)
                clock_step = (previous_active_time, run.active_time)
        frame = build_snapshot(
            input_source, input_validity, phase_code, challenge_session,
            run.stage_start_s + run.active_time if challenge_session is not None else None,
            run.stage_start_s + run.duration_s if challenge_session is not None else None,
        )

        # ---------------- Evaluation evidence ----------------
        evidence_session = challenge_session
        if evidence_session is None and pending_evaluations:
            evidence_session = pending_evaluations[-1][0]
        if sr is not None and hasattr(sr, "packets_since"):
            for packet in sr.packets_since(last_evidence_sequence):
                last_evidence_sequence = packet["sequence"]
                latency_meter.arrived(packet["sequence"], packet.get("read_perf_s", packet["host_s"]),
                                      packet.get("epoch"),
                                      packet.get("sample_time_s") if packet.get("timing_valid") else None)
                if evidence_session is not None:
                    evidence_session.add_packet(packet)
                    packet["run_id"] = evidence_session.run_id  # the log row says which run it belongs to
        now_host = time.monotonic()
        for pending in [item for item in pending_evaluations
                        if item[1] <= now_host or item[0] is not evidence_session]:
            pending_evaluations.remove(pending)
            evaluate_run(pending[0])

        # ---------------- Update gameplay ----------------
        amp_control.clear_shown()  # set again only if the character uses the control this frame
        if app_state in ("challenge", "zen") and run is not None:
            run.session_time += dt
            # None = no phase evidence this frame: nothing moves on it and nothing is credited.
            control_phase = frame.control_phase
            # The belt-driven character control is bypassed while keys drive the game.
            character_control = None if frame.source == Source.KEYBOARD else amp_control
            if run.intro_timer > 0:
                run.intro_timer = max(0.0, run.intro_timer - dt)
            else:
                run.tick_timer += dt
                if app_state == "zen":
                    # Zen stays centred: breathing is shown by body scale and
                    # a gentle lift/sink, never by forced progression.
                    run.player_x = w * 0.5
                    run.player_y = (ceiling_y + floor_y) * 0.5
                    run.player_vy = 0.0
                    amp_level = (character_control.level(time.monotonic())
                                 if character_control is not None else None)
                    if frame.signal_lost:
                        pass  # no input: the response stays where it was
                    elif amp_level is not None:  # continuous signal, no phase needed
                        # --control amplitude: follow the breath signal
                        # directly (same playout interpolation as Challenge)
                        # instead of waiting for the phase decision.
                        run.zen_visual_response = zen_amp_response.update(amp_level, dt)
                    elif control_phase is not None:  # no phase evidence: response stays
                        normalized_level = (
                            sr.latest_normalized_amp
                            if frame.source == Source.SENSOR
                            and sr is not None and sr.latest_normalized_amp is not None
                            and math.isfinite(sr.latest_normalized_amp)
                            else state.breath
                        )
                        run.zen_visual_response = step_zen_response(
                            run.zen_visual_response, control_phase, normalized_level, dt
                        )
                    run.zen_visual_scale = zen_scale(run.zen_visual_response)
                    if run.tick_timer >= 0.12:
                        run.tick_timer = 0.0
                        smoothness = clamp(1.0 - abs(state.slope) * 95.0, 0.0, 1.0)
                        run.calm = clamp(run.calm * 0.93 + 0.07 * smoothness, 0.0, 1.0)
                else:
                    if frame.paused:
                        # Driving input lost (or waiting for the user to resume):
                        # target time, character and scoring all stand still.
                        run.player_vy = 0.0
                    elif clock_step is None:  # route preview: the target has not started
                        if character_control is not None:
                            # Let the player see their breath move the
                            # character before the route starts.
                            motion = amplitude_motion(character_control, run, dt, ceiling_y, floor_y)
                            run.player_y = motion.y
                        else:
                            route_y = path_center_at(run.path, 0.0)
                            run.player_y = ceiling_y + route_y * (floor_y - ceiling_y)
                        run.player_vy = 0.0
                    else:
                        previous_active_time = clock_step[0]
                        if character_control is not None:
                            motion = amplitude_motion(character_control, run, dt, ceiling_y, floor_y)
                        elif control_phase is None:
                            motion = VerticalMotion(run.player_y, 0.0)  # no phase evidence: hold still
                        else:
                            motion = step_vertical_motion(
                                run.player_y, run.player_vy, control_phase, 0.5, dt,
                                ceiling_y + run.player_r, floor_y - run.player_r,
                                base_speed=80.0,
                            )
                        run.player_y = motion.y
                        run.player_vy = motion.velocity_y
                        for gate in run.gates:
                            if (gate.time_s in run.logged_gate_times
                                    or not previous_active_time < gate.time_s + ROUTE_DELAY_S <= run.active_time):
                                continue
                            run.logged_gate_times.add(gate.time_s)
                            span = max(1.0, floor_y - ceiling_y)
                            normalized_y = (run.player_y - ceiling_y) / span
                            in_opening = abs(normalized_y - gate.center_y) <= gate.half_opening
                            if session_log is not None and run_condition(run) != "cue_only":  # no gates drawn
                                # Decoration only (plan Section 9): where the character
                                # was at a gate, never a breathing error.
                                session_log.log_event(
                                    "ROUTE_GATE_VISUAL", app_state=app_state, game_mode=run.mode,
                                    character_in_opening=in_opening, decorative=True,
                                    target_phase=cue_name(cue_phase_at(run.cues, gate.time_s)),
                                    character_y=run.player_y,
                                    character_velocity=run.player_vy,
                                    challenge_time=gate.time_s,
                                    reached_character_at_s=run.active_time,  # cue time: gate + ROUTE_DELAY_S
                                    gate_center=gate.center_y,
                                    gate_half_opening=gate.half_opening,
                                )
            if (args.study_ui_validation and not args.manual_patterns and app_state == "zen"
                    and run is not None and run.session_time >= args.zen_duration):
                if session_log is not None:
                    session_log.log_event(
                        "STUDY_UI_COMPLETE", app_state="zen", game_mode="zen",
                        zen_duration_s=args.zen_duration,
                    )
                running = False

        frame_timer.mark("gameplay")
        selected_log_source = (
            "KEYBOARD" if frame.source == Source.KEYBOARD else
            "UNAVAILABLE" if frame.signal_lost else
            "STABLE" if use_stable_phase and state.stable_available else
            "UNAVAILABLE" if args.study_ui_validation and use_stable_phase else
            "RAW"
        )
        if session_log is not None:
            session_log.observe_state(app_state, selected_log_source)

            if app_state != logged_app_state:
                if logged_app_state in ("challenge", "zen"):
                    session_log.log_event(
                        "MODE_END", app_state=logged_app_state,
                        game_mode=logged_game_mode or logged_app_state,
                    )
                    if app_state in ("menu", "challenge_select"):  # Esc: left before the end
                        session_log.log_event(
                            "MODE_CANCEL", app_state=logged_app_state,
                            game_mode=logged_game_mode or logged_app_state,
                        )
                if app_state in ("challenge", "zen"):
                    session_log.log_event(
                        "MODE_START", app_state=app_state,
                        game_mode=(run.mode if run is not None else app_state),
                        observation_mode=(run.observation_mode if run is not None else False),
                        scoring_enabled=(False if run is not None and (run.observation_mode or not run.scored) else True),
                        technique=(run.schedule_key if run is not None and run.mode == "challenge" else ""),
                        run_id=(run.run_id if run is not None and run.mode == "challenge" else ""),
                        pattern=(run.schedule_label if run is not None and run.mode == "challenge" else ""),
                        cycles=(run.schedule_cycles if run is not None and run.mode == "challenge" else ""),
                        session_duration_s=(run.session_duration_s if run is not None and run.mode == "challenge" else ""),
                        difficulty=(run.difficulty_key if run is not None and run.mode == "challenge" else ""),
                        condition=run_condition(run),
                        # route drawn this much after cue time (D3); only where a route is shown
                        # (not cue only, not Zen); absent in logs made before this field
                        route_display_delay_s=(ROUTE_DELAY_S if run is not None and run.mode == "challenge"
                                               and run_condition(run) != "cue_only" else None),
                        input_source=frame.source_name.lower(),
                        algorithm_id="pc-stable-v1" if args.study_ui_validation else "selected_input",
                        target_plan=(run.session.plan.__dict__
                                     if run is not None and run.mode == "challenge" else None),
                        raw_increase_is_inhale=(run.session.raw_increase_is_inhale
                                                if run is not None and run.mode == "challenge" else None),
                        wear_start_host_s=(run.session.wear_start_s
                                           if run is not None and run.mode == "challenge" else None),
                    )
                    last_challenge_cue = None
                    last_detected_phase = None
                    last_motion_direction = None
                    last_zen_response = None
                logged_app_state = app_state
                logged_game_mode = run.mode if run is not None else None

            if app_state == "challenge" and run is not None:
                cue_key = (frame.cycle, frame.target_phase)
                if cue_key != last_challenge_cue:
                    last_challenge_cue = cue_key
                    session_log.log_event(
                        "CHALLENGE_CUE_TRANSITION", app_state=app_state,
                        game_mode=run.mode, target_phase=frame.target_label,
                        challenge_time=run.active_time, target_time_s=frame.target_s, cycle=frame.cycle,
                        cue_is_ground_truth=False,
                    )

            if app_state in ("challenge", "zen") and run is not None:
                if (args.study_ui_validation
                        and study_stable_ok != last_study_stable_available):
                    last_study_stable_available = study_stable_ok
                    if not study_stable_ok:
                        last_detected_phase = None
                    session_log.log_event(
                        "STUDY_STABLE_AVAILABLE" if study_stable_ok else "STUDY_STABLE_UNAVAILABLE",
                        app_state=app_state, game_mode=run.mode,
                        reason=state.stable_unavailable_reason if not study_stable_ok else "",
                    )
                current_detected = frame.phase_label
                if frame.control_phase is not None and current_detected != last_detected_phase:
                    last_detected_phase = current_detected
                    session_log.log_event(
                        "DETECTED_PHASE_TRANSITION", app_state=app_state,
                        game_mode=run.mode, selected_source=selected_log_source,
                        challenge_time=(run.active_time if run.mode == "challenge" else ""),
                        character_y=run.player_y, character_velocity=run.player_vy,
                        detected_phase=current_detected,
                    )
                if app_state == "challenge":
                    current_motion = motion_name(run.player_vy)
                    if current_motion != last_motion_direction:
                        last_motion_direction = current_motion
                        session_log.log_event(
                            "MOTION_DIRECTION_TRANSITION", app_state=app_state,
                            game_mode=run.mode, challenge_time=run.active_time,
                            character_y=run.player_y, character_velocity=run.player_vy,
                            motion=current_motion,
                        )
                else:
                    current_response = response_name(control_phase)
                    if current_response != last_zen_response:
                        last_zen_response = current_response
                        session_log.log_event(
                            "ZEN_RESPONSE_TRANSITION", app_state=app_state,
                            game_mode=run.mode, detected_phase=current_detected,
                            response=current_response,
                        )

            new_packets = (sr.packets_since(last_logged_packet_sequence)
                           if sr is not None and hasattr(sr, "packets_since") else [])
            for packet in new_packets:
                # Every sample drained this frame gets its own row (plan M1);
                # game-state columns are this frame's state.
                last_logged_packet_sequence = packet["sequence"]
                snapshot = calibration_runtime.snapshot
                if frame.target_phase is not None:
                    target_log_phase = frame.target_label
                elif app_state == "initialization" and snapshot is not None:
                    target_log_phase = {
                        "GUIDED_EX": "EXHALE",
                        "GUIDED_IN": "INHALE",
                        "SETTLE_REST": "REST",
                        "FREE_BREATH": "FREE",
                    }.get(snapshot.stage, "")
                elif app_state == "zen":
                    target_log_phase = "FREE"
                else:
                    target_log_phase = ""
                sample_has_game = app_state in ("challenge", "zen") and run is not None
                sample_row = {
                    "device_ms": packet.get("device_ms"),
                    # identity and timing evidence (device-time-v1): unique per
                    # row as (epoch, sample_id); gaps recorded where they occur
                    "sample_id": packet.get("sample_id"),
                    "epoch": packet.get("epoch"),
                    "sample_time_s": packet.get("sample_time_s"),
                    "time_basis": packet.get("time_basis"),
                    "timing_valid": packet.get("timing_valid"),
                    "gap_before": packet.get("gap_before"),
                    "raw": packet.get("raw"),
                    "filtered": packet.get("filtered"),
                    "amp": packet.get("amp"),
                    "firmware_phase": packet.get("firmware_phase"),
                    "stable_phase": (phase_name(packet["stable_phase"])
                                     if packet.get("stable_phase") is not None else ""),
                    "stable_confidence": packet.get("stable_confidence"),
                    "stable_normalized_slope": packet.get("stable_normalized_slope"),
                    "stable_normalized_amp": packet.get("stable_normalized_amp"),
                    "stable_robust_span": packet.get("stable_robust_span"),
                    "confidence_ok": packet.get("confidence_ok"),
                    "selected_source": selected_log_source,
                    "run_id": packet.get("run_id", ""),
                    "run_state": frame.run_state.value if frame.run_state is not None else "",
                    "target_time_s": frame.target_s,
                    "cycle": frame.cycle,
                    "stable_available": packet.get("stable_available", False),
                    "stable_unavailable_reason": packet.get("stable_unavailable_reason", ""),
                    "calibration_stage": snapshot.stage if snapshot is not None else "",
                    "calibration_status": snapshot.status if snapshot is not None else "",
                    "app_state": app_state,
                    "game_mode": run.mode if sample_has_game else "",
                    "target_phase": target_log_phase,
                    "character_y": run.player_y if sample_has_game else "",
                    "control_fraction_raw": (run.control_fraction_raw if sample_has_game
                                             and run.control_fraction_raw is not None else ""),
                    "character_velocity": run.player_vy if sample_has_game else "",
                    "challenge_time": (frame.target_s - run.stage_start_s  # same instant as target_time_s
                                       if sample_has_game and run.mode == "challenge" and frame.target_s is not None else ""),
                    "visual_response": run.zen_visual_response if sample_has_game and run.mode == "zen" else "",
                    "visual_scale": run.zen_visual_scale if sample_has_game and run.mode == "zen" else "",
                    "serial_line": packet.get("serial_line", ""),
                }
                session_log.log_sample(sample_row, timestamp=packet.get("host_s"))
                if telemetry is not None:
                    span_y = max(1.0, floor_y - ceiling_y)
                    telemetry.send({
                        **{key: value for key, value in sample_row.items() if key != "serial_line"},
                        "host_s": packet.get("host_s"),
                        "character_frac": ((run.player_y - ceiling_y) / span_y
                                           if sample_has_game else None),
                        "route_frac": (path_center_at(run.path, route_time_at_character(run.active_time, ROUTE_DELAY_S))
                                       if sample_has_game and run.mode == "challenge" else None),
                        "control_mode": args.control,
                    })
        if sr is not None and hasattr(sr, "discard_through"):
            # Release packets every active consumer has read: the session log
            # (when one is written) and calibration while Fit Check is still
            # collecting.  With no consumer, nothing needs to be kept.
            read_by_all = last_logged_packet_sequence if session_log is not None else sr.packet_sequence
            calibration_snapshot = calibration_runtime.snapshot
            calibration_collecting = calibration_runtime.controller is not None and (
                calibration_snapshot is None
                or calibration_snapshot.status not in ("PASS", "PASS_EARLY", "FAIL_REWEAR", "CANCELLED"))
            if calibration_collecting:
                read_by_all = min(read_by_all, calibration_runtime.last_packet_sequence)
            read_by_all = min(read_by_all, last_evidence_sequence)
            sr.discard_through(read_by_all)

        frame_timer.mark("logging")
        # ---------------- Render ----------------
        t_now = pygame.time.get_ticks() / 1000.0
        # Every screen of a cue-only run (intro, countdown, play, pause - all in "challenge" -
        # and its results) is drawn without game scenery.
        cue_only_screen = (app_state in ("challenge", "challenge_done", "challenge_fail")
                           and run is not None and run_condition(run) == "cue_only")
        if cue_only_screen:
            screen.fill((22, 40, 66))  # no scenery: the cue alone
        elif app_state == "zen":
            draw_gradient(screen, (240, 196, 94), (96, 154, 232), background_cache)
        else:
            draw_gradient(screen, (50, 180, 192), (67, 111, 200), background_cache)
        if app_state != "zen" and not cue_only_screen:
            draw_rain_streaks(screen, t_now)
        if not cue_only_screen:
            draw_ocean_layers(screen, t_now, floor_y - 4)

        if app_state == "menu":
            title = font_title.render("Breath Journey", True, (255, 244, 210))
            title_y = layout.safe[1] + (8 if layout.compact else 38)
            screen.blit(title, (w // 2 - title.get_width() // 2, title_y))

            subtitle = "Breath-responsive play: challenge or quiet, center-anchored Zen"
            sub = font.render(subtitle, True, (235, 240, 250))
            screen.blit(sub, (w // 2 - sub.get_width() // 2, title_y + title.get_height() + 4))

            left, right = map(pygame.Rect, layout.menu_cards)
            pygame.draw.rect(screen, (245, 228, 178), left, border_radius=24)
            pygame.draw.rect(screen, (252, 238, 202), right, border_radius=24)

            card_pad = round((16 if layout.compact else 24) * max(1.0, min(w / 1280.0, h / 720.0)))
            title_font = font if layout.compact else font_big
            screen.blit(title_font.render("1. Challenge Mode", True, (72, 62, 44)), (left.x + card_pad, left.y + card_pad))
            screen.blit(title_font.render("2. Zen Mode", True, (72, 62, 44)), (right.x + card_pad, right.y + card_pad))
            detail_y = card_pad + title_font.get_height() + 5
            selected_schedule = challenge_options.schedule
            pattern_names = ", ".join(item.label.split(" · ")[0].lower() for item in menu_schedules)
            challenge_copy = (f"{len(menu_schedules)} breathing patterns: {pattern_names}. "
                              f"Press 1 to choose · last: {selected_schedule.label.split(' · ')[0]}")
            if setup.cue_only:
                challenge_copy += " · CUE ONLY condition: the cue without the game"
            elif setup.pacer:
                challenge_copy += " · PACER condition: character follows the cue"
            if selected_schedule.slow_opt_in:
                challenge_copy += " · user-selected slow practice, no medical claim"
            blit_lines(screen, font_small, challenge_copy, (92, 76, 52), pygame.Rect(left.x + card_pad, left.y + detail_y, left.w - card_pad * 2, left.h - detail_y - 8), 3)
            blit_lines(screen, font_small, "No fail state or forced travel; breathe and observe the response", (92, 76, 52), pygame.Rect(right.x + card_pad, right.y + detail_y, right.w - card_pad * 2, right.h - detail_y - 8))

            footer = pygame.Rect(layout.menu_footer)
            control = font_small.render("Keyboard: Space/W/Up inhale   Shift/S hold   release exhale   K keyboard/belt", True, (235, 242, 252))
            mode_text = frame.source_name + (" (no signal)" if frame.signal_lost else "")
            footer_status = (
                ("OBSERVATION · LOW CONF · SCORE OFF · LOGGING ON" if layout.compact else
                 f"OBSERVATION · confidence LOW/UNVERIFIED · scoring OFF · logging ON · Source: {mode_text}")
                if observation_mode else
                f"Source: {mode_text}   I Fit Check   F3 Diagnostics   F4 Raw/Stable A/B   Q/Esc Quit"
            )
            input_state = font_small.render(
                footer_status,
                True,
                (235, 242, 252),
            )
            screen.blit(control, (footer.centerx - control.get_width() // 2, footer.y))
            screen.blit(input_state, (footer.centerx - input_state.get_width() // 2, footer.y + font_small.get_height() + 4))
        elif app_state == "challenge_select":
            draw_pattern_list(screen, layout, font, font_small, font_big, font_title, setup, challenge_options)
        elif app_state == "challenge_setup":
            draw_challenge_setup(screen, layout, font, font_small, font_big, setup)
        elif app_state == "initialization":
            fit_check_redo_rect = draw_calibration_panel(screen, layout, font, font_small, font_big,
                                                         calibration_runtime)
        else:
            if run is not None:
                # Entities
                if run.mode == "challenge" and run_condition(run) == "cue_only":
                    pass  # drawn with the cue below
                elif run.mode == "challenge":
                    draw_challenge_route(screen, run, ceiling_y, floor_y)
                    draw_player(screen, run.player_x, shown_character_y(run, ceiling_y, floor_y), run.player_r, t_now)
                else:
                    visual_scale = max(1.0, min(w / 1280.0, h / 720.0))
                    base_radius = 26 if layout.compact else round(32 * visual_scale)
                    pose = zen_pose_from_response(
                        (ceiling_y + floor_y) * 0.5,
                        run.zen_visual_response, t_now, base_radius,
                    )
                    draw_zen_player(screen, w * 0.5, pose, t_now)

                # A quiet, fixed HUD band keeps text away from moving scenery.
                hud_panel = pygame.Rect(layout.header)
                pygame.draw.rect(screen, (30, 55, 91), hud_panel, border_radius=18)

                is_challenge = run.mode == "challenge"
                if is_challenge:
                    progress = clamp((run.level_index + run.active_time / max(1.0, run.duration_s)) / len(LEVELS), 0.0, 1.0)
                    bar_w = min(440, round(hud_panel.w * (0.36 if layout.compact else 0.40)))
                    bar_x, bar_y, bar_h = hud_panel.centerx - bar_w // 2, hud_panel.y + 17, 10 if layout.compact else 16
                    pygame.draw.rect(screen, (241, 231, 195), (bar_x, bar_y, bar_w, bar_h), border_radius=9)
                    pygame.draw.rect(screen, (124, 227, 178), (bar_x, bar_y, int(bar_w * progress), bar_h), border_radius=9)
                    pct = font_small.render(f"{int(progress * 100)}%", True, (255, 244, 214))
                    screen.blit(pct, (bar_x + bar_w + 10, bar_y - 4))
                else:
                    calm_w = min(440, round(hud_panel.w * (0.36 if layout.compact else 0.40)))
                    calm_x, calm_y, calm_h = hud_panel.centerx - calm_w // 2, hud_panel.y + 17, 10 if layout.compact else 16
                    pygame.draw.rect(screen, (255, 243, 219), (calm_x, calm_y, calm_w, calm_h), border_radius=9)
                    pygame.draw.rect(screen, (255, 191, 119), (calm_x, calm_y, int(calm_w * run.calm), calm_h), border_radius=9)
                    calm_txt = font_small.render("STABILITY", True, (255, 245, 220))
                    screen.blit(calm_txt, (calm_x + calm_w + 10, calm_y - 4))

                mode_label = f"CHALLENGE / {challenge_length_label(challenge_options.schedule, run.session_duration_s).upper()}" if is_challenge else "ZEN / FREE BREATHING"
                mode_txt = font_small.render(mode_label, True, (205, 237, 242))
                screen.blit(mode_txt, (hud_panel.x + 14, hud_panel.y + 10))

                score_label = (f"Cycle {frame.cycle}/{run.session.cycles}" if is_challenge and frame.cycle
                               else "")
                score_txt = font.render(score_label, True, (255, 232, 172))
                screen.blit(score_txt, (hud_panel.right - score_txt.get_width() - 14, hud_panel.y + 8))

                # Unmissable: what drives the character and what this run measures.
                chip_x = hud_panel.x
                for chip_copy in condition_labels(run, frame, state.using_serial):
                    chip_text = font_small.render(chip_copy, True, (72, 52, 20))
                    chip = pygame.Rect(0, 0, chip_text.get_width() + 24, chip_text.get_height() + 10)
                    chip.topleft = (chip_x, hud_panel.bottom + 8)
                    pygame.draw.rect(screen, (255, 214, 120), chip, border_radius=14)
                    screen.blit(chip_text, (chip.x + 12, chip.y + 5))
                    chip_x = chip.right + 8

                target = frame.target_cue_code if is_challenge else None
                if is_challenge:
                    current_cue = next((cue for cue in run.cues if cue.starts_at_s <= run.active_time < cue.starts_at_s + cue.duration_s), run.cues[-1])
                    coach_prog = (run.active_time - current_cue.starts_at_s) / max(current_cue.duration_s, 1e-6)
                    cue_index = run.cues.index(current_cue)
                    next_cue = run.cues[cue_index + 1] if cue_index + 1 < len(run.cues) else None
                    cue_remaining = max(0.0, current_cue.starts_at_s + current_cue.duration_s - run.active_time)
                    coach_x, coach_y, coach_w, coach_h = layout.coach
                    strip_top = layout.breath_status[1]
                    if frame.target_s is not None and coach_y - 6 - strip_top >= 24:
                        shown = breath_lane_shown(run, frame)
                        draw_rhythm_strip(
                            screen, font_small, (coach_x, strip_top, coach_w, coach_y - 6 - strip_top),
                            strip_view(run.session.timeline,
                                       run.session.display_onsets(time.monotonic()) if shown else (),
                                       frame.target_s),
                            show_breath=shown,
                        )
                    pygame.draw.rect(screen, (237, 225, 196), (coach_x, coach_y, coach_w, coach_h), border_radius=7)
                    pygame.draw.rect(screen, (255, 208, 106), (coach_x, coach_y, int(coach_w * coach_prog), coach_h), border_radius=7)
                    hint_text = phase_hint(target)
                    if next_cue is not None:
                        hint_text += f" · NEXT {phase_hint(next_cue.phase)} {cue_remaining:.1f}s"
                    if run_condition(run) == "cue_only":
                        draw_cue_only(screen, font, font_big,
                                      (layout.play_safe[0], ceiling_y, layout.play_safe[2] - layout.play_safe[0],
                                       floor_y - ceiling_y),
                                      run, target, cue_remaining)
                    elif not show_debug:
                        draw_bubble_hint(
                            screen, font, run.player_x + 36, shown_character_y(run, ceiling_y, floor_y) - 82,
                            hint_text, layout.play_safe,
                        )

                source = frame.source_name + (" (signal lost)" if frame.signal_lost else "")
                detail_copy = f"{run.level_name}  |  {run.level_desc}  |  {run.schedule_label}" if is_challenge else f"{run.level_name}  |  {run.level_desc}"
                details = font_small.render(detail_copy, True, (234, 244, 250))
                screen.blit(details, (hud_panel.x + 14, hud_panel.bottom - details.get_height() - 8))

                if is_challenge:
                    remaining = max(0, round(run.duration_s - run.active_time))
                    stats_text = f"{remaining}s left    P / Esc: stop"
                else:
                    stats_text = f"Session {int(run.session_time)}s    No target rhythm / no fail condition"
                stats = font_small.render(stats_text, True, (239, 248, 255))
                if not layout.compact:
                    screen.blit(stats, (hud_panel.right - stats.get_width() - 14, hud_panel.bottom - stats.get_height() - 8))

                # Target, detected input, and actual movement are deliberately
                # separate: an EXHALE command can briefly coexist with upward
                # momentum while the controller reverses direction.
                breath_panel = pygame.Rect(layout.breath_status)
                pygame.draw.rect(screen, (30, 55, 91), breath_panel, border_radius=16)
                target_text = frame.target_label if is_challenge else "FREE"
                response_label = (
                    motion_name(run.player_vy) if is_challenge
                    else response_name(frame.control_phase)
                )
                response_key = "Motion" if is_challenge else "Response"
                # What drives the game, from the frame's one snapshot (keys when keys drive it).
                status_line = f"Target: {target_text}    Detected: {frame.phase_label}    {response_key}: {response_label}"
                if run_condition(run) == "cue_only":
                    status_line = f"Target: {target_text}"  # no character, no breath feedback
                status_surface = font_small.render(status_line, True, (246, 247, 238))
                source_surface = font_small.render(f"Input source: {source}", True, (174, 224, 230))
                screen.blit(status_surface, (breath_panel.x + 14, breath_panel.y + 7))
                phase_source = (
                    "STABLE" if use_stable_phase and state.stable_available else
                    "UNAVAILABLE" if args.study_ui_validation and use_stable_phase else
                    "FIRMWARE"
                )
                confidence_copy = f"{state.confidence:.2f}" if state.confidence is not None else "N/A"
                if run.observation_mode:
                    source_copy = "RESEARCH / OBSERVATION · confidence LOW/UNVERIFIED · scoring OFF · logging ON"
                else:
                    source_copy = (
                        f"Input {source} · Phase {phase_source} · conf {confidence_copy} · amp ≠ lung capacity"
                        if layout.compact else
                        f"Input: {source}   Phase input: {phase_source}   confidence: {confidence_copy}   amp is not lung capacity"
                    )
                source_surface = font_small.render(source_copy, True, (174, 224, 230))
                screen.blit(source_surface, (breath_panel.x + 14, breath_panel.bottom - source_surface.get_height() - 7))

                if is_challenge and run.preview_timer > 0:
                    preview_copy = font.render(
                        (f"Starts in {run.preview_timer:.1f}s" if run_condition(run) == "cue_only"
                         else f"Route preview · starts in {run.preview_timer:.1f}s"), True, (72, 62, 44)
                    )
                    preview_box = pygame.Rect(0, 0, preview_copy.get_width() + 28, preview_copy.get_height() + 14)
                    preview_box.midtop = (w // 2, ceiling_y + 10)
                    pygame.draw.rect(screen, (253, 242, 216), preview_box, border_radius=16)
                    screen.blit(preview_copy, (preview_box.x + 14, preview_box.y + 7))

                if is_challenge and frame.paused:
                    pause_box = pygame.Rect(layout.intro)
                    pygame.draw.rect(screen, (253, 242, 216), pause_box, border_radius=22)
                    interrupted_cycle = run.session.interruptions[-1].cycle
                    if frame.can_resume:
                        pause_title_copy = "Signal back — press Enter to resume"
                        pause_copy = f"Cycle {interrupted_cycle} was interrupted and restarts from its beginning. P / Esc: stop."
                    else:
                        pause_title_copy = "Signal lost — run paused"
                        pause_copy = (f"Cycle {interrupted_cycle} is interrupted; nothing is evaluated while the belt is silent. "
                                      "Check the belt contact. P / Esc: stop.")
                    pause_title = font_big.render(pause_title_copy, True, (82, 64, 44))
                    screen.blit(pause_title, (pause_box.centerx - pause_title.get_width() // 2, pause_box.y + 12))
                    blit_lines(screen, font_small, pause_copy, (102, 79, 57), pygame.Rect(pause_box.x + 20, pause_box.y + 18 + pause_title.get_height(), pause_box.w - 40, 50), 2)
                elif not is_challenge and frame.signal_lost:
                    lost_text = font_small.render("SIGNAL LOST · check the belt", True, (72, 52, 20))
                    lost_chip = pygame.Rect(0, 0, lost_text.get_width() + 24, lost_text.get_height() + 10)
                    lost_chip.topleft = (hud_panel.x, hud_panel.bottom + 8)
                    pygame.draw.rect(screen, (255, 214, 120), lost_chip, border_radius=14)
                    screen.blit(lost_text, (lost_chip.x + 12, lost_chip.y + 5))

                if run.intro_timer > 0 and not show_debug:
                    intro_box = pygame.Rect(layout.intro)
                    pygame.draw.rect(screen, (253, 242, 216), intro_box, border_radius=22)
                    t1 = font_big.render(run.level_name if is_challenge else "Zen Mode", True, (82, 64, 44))
                    t2 = font.render(run.level_desc, True, (90, 70, 50))
                    intro_hint = (
                        "Breathe with the circle: larger = breathe in, smaller = breathe out"
                        if is_challenge and run_condition(run) == "cue_only" else
                        "Follow the cue; the route and gates are decoration and do not count"
                        if is_challenge
                        else "Breathe freely; there is no target rhythm or fail condition"
                    )
                    t3 = font_small.render(intro_hint, True, (102, 79, 57))
                    screen.blit(t1, (intro_box.centerx - t1.get_width() // 2, intro_box.y + 10))
                    copy_y = intro_box.y + 14 + t1.get_height()
                    screen.blit(t2, (intro_box.centerx - t2.get_width() // 2, copy_y))
                    if not layout.compact:
                        screen.blit(t3, (intro_box.centerx - t3.get_width() // 2, copy_y + t2.get_height() + 4))

        if app_state in ("challenge_done", "challenge_fail"):
            result_scale = max(1.0, min(w / 1280.0, h / 720.0))
            desired_result_w = 680 if layout.compact else round(800 * result_scale)
            panel_w = min(desired_result_w, w - layout.safe[0] * 4)
            panel_h = min(280 if layout.compact else round(300 * result_scale), h - layout.safe[1] * 6)
            panel = pygame.Rect((w - panel_w) // 2, (h - panel_h) // 2, panel_w, panel_h)
            pygame.draw.rect(screen, (250, 240, 213), panel, border_radius=24)
            title = font_big.render(final_text, True, (88, 68, 50))
            schedule_surface = font_small.render(f"Selected rhythm: {final_schedule}", True, (102, 79, 57))
            screen.blit(title, (panel.centerx - title.get_width() // 2, panel.y + 24))
            line_y = panel.y + 34 + title.get_height()
            for line in result_lines(shown_result["evaluation"], **result_flags):
                surface = font_small.render(line, True, (88, 68, 50))
                screen.blit(surface, (panel.centerx - surface.get_width() // 2, line_y))
                line_y += surface.get_height() + 6
            screen.blit(schedule_surface, (panel.centerx - schedule_surface.get_width() // 2, line_y + 4))
            hint_copy = "1 retry · P other pattern · 2 Zen · I Fit Check details · R menu"
            if questionnaire_url:
                hint_copy = questionnaire_hint(questionnaire_run["opened"]) + " · " + hint_copy
            hint = font_small.render(hint_copy, True, (88, 68, 50))
            screen.blit(hint, (panel.centerx - hint.get_width() // 2, panel.bottom - hint.get_height() - 18))

        if show_debug:
            debug_panel = pygame.Rect(layout.diagnostics)
            pygame.draw.rect(screen, (18, 31, 52), debug_panel, border_radius=14)
            pygame.draw.rect(screen, (111, 212, 210), debug_panel, 2, border_radius=14)
            raw_value = getattr(sr, "latest_raw", None) if sr is not None else None
            if sr is not None and sr.last_ok_time > 0:
                serial_age = max(0.0, time.time() - sr.last_ok_time)
                age_text = f"{serial_age:.3f}s"
            else:
                age_text = "N/A"
            stable_text = (
                phase_name(state.stable_phase) if state.stable_available and state.stable_phase is not None
                else f"UNAVAILABLE ({state.stable_unavailable_reason})"
            )
            selected_source = (
                "STABLE" if use_stable_phase and state.stable_available else
                "UNAVAILABLE" if args.study_ui_validation and use_stable_phase else
                "FIRMWARE"
            )
            confidence_text = f"{state.confidence:.2f}" if state.confidence is not None else "N/A"
            debug_lines = [
                "DIAGNOSTICS (F3)",
                (f"raw {raw_value:.1f}  amp {state.breath:.3f}" if raw_value is not None else f"raw N/A  amp {state.breath:.3f}"),
                f"firmware: {phase_name(state.firmware_phase)}",
                f"stable: {stable_text}",
                f"confidence {confidence_text}  selected {selected_source}",
                f"serial age {age_text}  FPS {clock.get_fps():.1f}",
            ]
            for index, line in enumerate(debug_lines):
                color = (157, 239, 226) if index == 0 else (238, 244, 248)
                line_surface = font_small.render(line, True, color)
                line_step = 19 if layout.compact else 23
                screen.blit(line_surface, (debug_panel.x + 14, debug_panel.y + 8 + index * line_step))

        frame_timer.mark("render")
        pygame.display.flip()
        latency_meter.shown(time.perf_counter(), amp_control.left_key, amp_control.right_key,
                            amp_control.right_weight)
        frame_timer.mark("flip")
        stall = frame_timer.end()
        if stall is not None and session_log is not None:
            session_log.log_event("FRAME_STALL", app_state=app_state, **stall)
        if args.screenshot:
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(screen, str(args.screenshot))
            running = False

    if app_state == "challenge":
        cancel_challenge(run)  # quitting during a run cancels it (one cancelled record)
    for pending_session, _deadline in pending_evaluations:
        evaluate_run(pending_session)
    if session_log is not None:
        session_log.set_calibration_result(calibration_runtime.snapshot)
        session_log.log_event(
            "FRAME_TIMING_SUMMARY", app_state=app_state, frames=frame_timer.frames,
            stalls=frame_timer.stalls, worst_frame_s=round(frame_timer.worst_s, 4),
            stall_threshold_s=frame_timer.threshold_s,
            software_latency=latency_meter.summary(),
            feedback_filters=FEEDBACK_FILTERS,
        )
        session_log.log_event(
            "APP_END", app_state=app_state,
            game_mode=(run.mode if run is not None else ""),
        )
        session_log.close()
    if calibration_sounds is not None:
        calibration_sounds.close()
    pygame.quit()


if __name__ == "__main__":
    main()
