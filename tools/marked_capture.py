"""Non-blocking serial capture with timestamped breathing cues.

Serial reading, cue scheduling, and sound playback run independently.  A
blocking Windows beep therefore cannot pause the serial reader.  Cue events
are instructions, not measurements of the participant's physiological phase.
"""

from __future__ import annotations

import argparse
import array
import csv
import datetime as dt
import math
import os
import queue
import re
import threading
import time
from dataclasses import dataclass

try:
    import serial
except Exception:  # pragma: no cover - exercised only without pyserial
    serial = None


NUMBER = r"[-+]?\d*\.?\d+"
KEY_VALUE_RE = re.compile(rf"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*({NUMBER}|[A-Za-z_]+)")


def parse_serial_packet(line: str) -> dict[str, str | float]:
    """Parse extensible key=value firmware output without inventing fields."""
    parsed: dict[str, str | float] = {}
    aliases = {
        "ms": "device_ms",
        "t_ms": "device_ms",
        "raw": "raw",
        "adc": "raw",
        "filtered": "filtered",
        "rfilt": "filtered",
        "amp": "amp",
        "phase": "predicted_phase",
    }
    for key, value in KEY_VALUE_RE.findall(line.strip()):
        output_key = aliases.get(key.lower())
        if output_key is None:
            continue
        try:
            parsed[output_key] = float(value)
        except ValueError:
            parsed[output_key] = value.upper()
    return parsed


@dataclass(frozen=True)
class Cue:
    offset_s: float
    event: str
    condition: str = ""
    protocol_phase: str = ""
    scored: bool = False
    cycle_index: int | str = ""


def build_cue_schedule(
    start_delay_s: float = 16.0,
    rest_s: float = 5.0,
    exhale_s: float = 5.0,
    inhale_s: float = 5.0,
    cycles: int = 3,
    post_rest_s: float = 5.0,
    free_breath_s: float = 0.0,
    first_phase: str = "ex",
) -> list[Cue]:
    if min(start_delay_s, rest_s, exhale_s, inhale_s,
           post_rest_s, free_breath_s) < 0 or cycles < 1:
        raise ValueError("durations must be non-negative and cycles must be >= 1")
    if first_phase not in ("ex", "in"):
        raise ValueError("first_phase must be 'ex' or 'in'")
    cues = [Cue(0.0, "SESSION_START")]
    cursor = start_delay_s
    # A zero-length rest is omitted, so hold-free captures contain no
    # REST/POST_REST (HOLD-labelled) cue at all.
    if rest_s > 0:
        cues.append(Cue(cursor, "REST_START"))
        cursor += rest_s
    order = ((("INHALE", inhale_s), ("EXHALE", exhale_s)) if first_phase == "in"
             else (("EXHALE", exhale_s), ("INHALE", inhale_s)))
    for index in range(1, cycles + 1):
        for name, duration in order:
            cues.append(Cue(cursor, f"{name}_START_{index}"))
            cursor += duration
    if post_rest_s > 0:
        cues.append(Cue(cursor, "POST_REST_START"))
        cursor += post_rest_s
    if free_breath_s > 0:
        cues.append(Cue(cursor, "FREE_BREATH_START"))
        cursor += free_breath_s
    cues.append(Cue(cursor, "END_CUE"))
    return cues


def build_validation_schedule() -> list[Cue]:
    """Return the legacy validation-v1 schedule for replay compatibility.

    The first cycle in every paced condition is practice and is explicitly
    excluded from scoring.  Natural breathing, breaks and recovery have no
    protocol phase label.  HOLD is labelled only inside the instructed-hold
    condition.
    """
    cues = [
        Cue(0.0, "SESSION_START"),
        Cue(0.0, "FIT_CHECK_START", "fit_check"),
        Cue(30.0, "NATURAL_START", "natural"),
    ]
    cursor = 60.0

    def add_cycles(condition, durations, scored_cycles):
        nonlocal cursor
        cues.append(Cue(cursor, f"{condition.upper()}_BLOCK_START", condition))
        for cycle in range(0, scored_cycles + 1):
            scored = cycle > 0
            suffix = str(cycle) if scored else "PRACTICE"
            for phase, duration in durations:
                event_phase = "INHALE" if phase == "IN" else (
                    "EXHALE" if phase == "EX" else phase
                )
                cues.append(Cue(
                    cursor, f"{event_phase}_START_{condition.upper()}_{suffix}",
                    condition, phase, scored, cycle,
                ))
                cursor += duration

    add_cycles("normal", (("IN", 2.0), ("EX", 2.0)), 8)
    cues.append(Cue(cursor, "BREAK_START_AFTER_NORMAL", "break"))
    cursor += 10.0
    add_cycles("deep", (("IN", 4.0), ("EX", 6.0)), 4)
    cues.append(Cue(cursor, "BREAK_START_AFTER_DEEP", "break"))
    cursor += 10.0
    add_cycles("rapid", (("IN", 1.5), ("EX", 1.5)), 8)
    cues.append(Cue(cursor, "BREAK_START_AFTER_RAPID", "break"))
    cursor += 15.0
    add_cycles(
        "hold",
        (("IN", 4.0), ("HOLD", 5.0), ("EX", 6.0), ("RECOVERY", 5.0)),
        2,
    )
    cues.append(Cue(cursor, "QUIET_RECOVERY_START", "recovery"))
    cursor += 20.0
    cues.append(Cue(cursor, "END_CUE"))
    return cues


def build_validation_v2_schedule() -> list[Cue]:
    """Return validation-v2: IN/EX conditions only, with no HOLD target.

    The common natural, normal, deep and rapid portions retain their v1 timing
    so an older Wear A can be compared with a v2 Wear B on those conditions.
    The former HOLD block is not replaced with an equal-duration rest because
    rest cannot reproduce its burden; the session instead ends after a
    20-second quiet recovery, reducing unnecessary participant load.
    """
    v1 = build_validation_schedule()
    keep = [cue for cue in v1 if cue.offset_s < 193.0]
    keep.append(Cue(193.0, "QUIET_RECOVERY_START", "recovery"))
    keep.append(Cue(213.0, "END_CUE"))
    return keep


def default_outfile() -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join("logs", f"marked_breath_{stamp}.csv")


def tone_sequence_for_event(event: str) -> list[tuple[int, int]]:
    """Return language-neutral (frequency Hz, duration ms) cue tones."""
    if event == "FIT_CHECK_START" or event.endswith("_BLOCK_START"):
        return []  # Metadata boundary; the simultaneous phase cue is audible.
    if event.startswith("EXHALE") or event == "LOW_EX":
        return [(330, 550)]  # Low tone: exhale.
    if event.startswith("INHALE") or event == "HIGH_IN":
        return [(880, 550)]  # High tone: inhale.
    if event.startswith("HOLD"):
        return [(660, 800)]  # Mid tone: instructed hold only.
    if event.startswith("RECOVERY"):
        return [(550, 300)]
    if event == "SESSION_START":
        return [(660, 150), (660, 150)]
    if event == "END_CUE":
        return [(660, 120), (660, 120), (660, 120)]
    return [(550, 220)]  # Neutral tone: rest transition.


class PygameTonePlayer:
    """Language-neutral tones routed through the same SDL audio path as the game."""

    SAMPLE_RATE = 44100

    def __init__(self) -> None:
        import pygame

        self.pygame = pygame
        if pygame.mixer.get_init() is None:
            pygame.mixer.init(
                frequency=self.SAMPLE_RATE, size=-16, channels=1, buffer=512
            )
        self.cache: dict[tuple[int, int], object] = {}

    def _tone(self, frequency_hz: int, duration_ms: int):
        key = (frequency_hz, duration_ms)
        if key in self.cache:
            return self.cache[key]
        sample_count = int(self.SAMPLE_RATE * duration_ms / 1000)
        fade_count = max(1, int(self.SAMPLE_RATE * 0.02))
        samples = array.array("h")
        for index in range(sample_count):
            envelope = min(1.0, index / fade_count, (sample_count - index - 1) / fade_count)
            samples.append(int(14000 * envelope * math.sin(
                2.0 * math.pi * frequency_hz * index / self.SAMPLE_RATE
            )))
        sound = self.pygame.mixer.Sound(buffer=samples.tobytes())
        self.cache[key] = sound
        return sound

    def _play(self, frequency_hz: int, duration_ms: int) -> None:
        channel = self._tone(frequency_hz, duration_ms).play()
        while channel is not None and channel.get_busy():
            time.sleep(0.01)

    def __call__(self, event: str) -> None:
        sequence = tone_sequence_for_event(event)
        for index, (frequency_hz, duration_ms) in enumerate(sequence):
            if index:
                time.sleep(0.10)
            self._play(frequency_hz, duration_ms)


class SoundWorker:
    """Play cue sounds away from both the reader and scheduler threads."""

    def __init__(self, enabled: bool = True, player=None):
        self.enabled = enabled
        self._uses_default = player is None
        self.player = player or self._play_default
        self.items: queue.Queue[str | None] = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def submit(self, event: str) -> None:
        self.items.put_nowait(event)

    def close(self) -> None:
        self.items.put(None)
        self.thread.join(timeout=2.0)

    def _run(self) -> None:
        if self.enabled and self._uses_default:
            # Initialize the audio device inside its worker thread.
            self.player = PygameTonePlayer()
        while True:
            event = self.items.get()
            if event is None:
                return
            if not self.enabled:
                continue
            self.player(event)

    @staticmethod
    def _play_default(event: str) -> None:
        # Replaced by PygameTonePlayer when the worker starts. Keeping this
        # fallback makes an injected/called default safe in unusual contexts.
        PygameTonePlayer()(event)


class SerialReaderThread(threading.Thread):
    def __init__(self, port, origin_s: float, output: queue.Queue, stop: threading.Event):
        super().__init__(daemon=True)
        self.port = port
        self.origin_s = origin_s
        self.output = output
        self.stop = stop

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                payload = self.port.readline()
            except Exception as exc:
                self.output.put(("error", time.monotonic() - self.origin_s, str(exc)))
                return
            if not payload:
                continue
            received = time.monotonic() - self.origin_s
            line = payload.decode(errors="ignore").strip()
            if line:
                self.output.put(("sample", received, line))


FIELDS = [
    "row_type",
    "host_monotonic_s",
    "host_wall_utc",
    "raw",
    "cue_event",
    "device_ms",
    "filtered",
    "amp",
    "predicted_phase",
    "source_sample_monotonic_s",
    "sample_age_s",
    "serial_line",
    "protocol",
    "participant_id",
    "wear_id",
    "preload_percent",
    "protocol_adherence",
    "session_note",
    "condition",
    "protocol_phase",
    "scored",
    "cycle_index",
]


def _row(
    timestamp_s: float,
    event: str = "",
    line: str = "",
    source_sample_monotonic_s: float | None = None,
    context: dict[str, object] | None = None,
    cue: Cue | None = None,
) -> dict[str, object]:
    values = parse_serial_packet(line) if line else {}
    row_type = "cue" if event else "sample"
    age = ""
    source_time = ""
    if source_sample_monotonic_s is not None:
        source_time = f"{source_sample_monotonic_s:.6f}"
        age = f"{max(0.0, timestamp_s - source_sample_monotonic_s):.6f}"
    row = {
        "row_type": row_type,
        "host_monotonic_s": f"{timestamp_s:.6f}",
        "host_wall_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
        "raw": values.get("raw", ""),
        "cue_event": event,
        "device_ms": values.get("device_ms", ""),
        "filtered": values.get("filtered", ""),
        "amp": values.get("amp", ""),
        "predicted_phase": values.get("predicted_phase", ""),
        "source_sample_monotonic_s": source_time,
        "sample_age_s": age,
        "serial_line": line,
    }
    if context:
        row.update({key: context.get(key, "") for key in (
            "protocol", "participant_id", "wear_id", "preload_percent",
            "protocol_adherence", "session_note",
        )})
    if cue is not None:
        row.update({
            "condition": cue.condition,
            "protocol_phase": cue.protocol_phase,
            "scored": "1" if cue.scored else "0",
            "cycle_index": cue.cycle_index,
        })
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Serial port, e.g. COM4")
    parser.add_argument("--baud", type=int, default=9600)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--protocol", choices=("legacy", "validation-v1", "validation-v2"),
        default="legacy",
    )
    parser.add_argument("--participant-id", default="anonymous",
                        help="Anonymous study code only; do not enter a name")
    parser.add_argument("--wear-id", default="", help="Wear A/B or another anonymous fit code")
    parser.add_argument("--preload-percent", type=float, default=None)
    parser.add_argument(
        "--protocol-adherence",
        choices=("pending", "self_reported_full", "deviation"),
        default="pending",
        help="Usually pending at capture; record the final attestation in study_feedback.py",
    )
    parser.add_argument("--session-note", default="", help="Non-identifying note only")
    parser.add_argument("--start-delay", type=float, default=16.0,
                        help="Seconds before REST_START; use >=16 after opening current game firmware")
    parser.add_argument("--rest", type=float, default=5.0)
    parser.add_argument("--exhale", type=float, default=5.0)
    parser.add_argument("--inhale", type=float, default=5.0)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--first-phase", choices=("ex", "in"), default="ex",
                        help="legacy protocol: start each cycle with exhale (default) or inhale")
    parser.add_argument("--post-rest", type=float, default=5.0)
    parser.add_argument("--free-breath", type=float, default=0.0,
                        help="Seconds of explicit free-breath validation after post-rest")
    parser.add_argument("--silent", action="store_true")
    args = parser.parse_args()

    if serial is None:
        raise RuntimeError("pyserial is required: python -m pip install pyserial")

    if args.preload_percent is not None and not 0 <= args.preload_percent <= 100:
        parser.error("--preload-percent must be between 0 and 100")
    schedule = (
        build_validation_v2_schedule()
        if args.protocol == "validation-v2"
        else build_validation_schedule()
        if args.protocol == "validation-v1"
        else build_cue_schedule(
            args.start_delay, args.rest, args.exhale, args.inhale, args.cycles,
            args.post_rest, args.free_breath, args.first_phase,
        )
    )
    context = {
        "protocol": args.protocol,
        "participant_id": args.participant_id,
        "wear_id": args.wear_id,
        "preload_percent": "" if args.preload_percent is None else args.preload_percent,
        "protocol_adherence": args.protocol_adherence,
        "session_note": args.session_note,
    }
    out_path = args.out or default_outfile()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    port = serial.Serial(args.port, args.baud, timeout=0.05)
    origin = time.monotonic()
    messages: queue.Queue = queue.Queue()
    stop = threading.Event()
    reader = SerialReaderThread(port, origin, messages, stop)
    sounds = SoundWorker(enabled=not args.silent)
    reader.start()
    sounds.start()

    cue_index = 0
    sample_count = 0
    ignored_count = 0
    latest_sample: tuple[float, str] | None = None
    print(f"[marked-capture] {args.port} @ {args.baud}; output={out_path}")
    print("[marked-capture] cues are instructions, not physiological ground truth")

    try:
        with open(out_path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            while cue_index < len(schedule) or not messages.empty():
                # Drain packets first so each cue row contains the freshest available
                # sensor snapshot.  The snapshot is evidence of what the device last
                # reported; it is not a claim that the instructed action occurred.
                while True:
                    try:
                        kind, timestamp_s, value = messages.get_nowait()
                    except queue.Empty:
                        break
                    if kind == "error":
                        raise RuntimeError(f"serial reader failed: {value}")
                    latest_sample = (timestamp_s, value)
                    row = _row(timestamp_s, line=value, context=context)
                    if row["raw"] == "":
                        ignored_count += 1
                    writer.writerow(row)
                    sample_count += 1

                elapsed = time.monotonic() - origin
                while cue_index < len(schedule) and elapsed >= schedule[cue_index].offset_s:
                    cue = schedule[cue_index]
                    # Record actual dispatch time, not the ideal schedule time.
                    # This makes scheduler jitter visible during evaluation.
                    elapsed = time.monotonic() - origin
                    snapshot_time, snapshot_line = latest_sample or (None, "")
                    writer.writerow(_row(
                        elapsed,
                        event=cue.event,
                        line=snapshot_line,
                        source_sample_monotonic_s=snapshot_time,
                        context=context,
                        cue=cue,
                    ))
                    stream.flush()
                    sounds.submit(cue.event)
                    print(f"[{elapsed:7.3f}s] {cue.event} (scheduled {cue.offset_s:.3f}s)")
                    cue_index += 1

                try:
                    kind, timestamp_s, value = messages.get(timeout=0.005)
                except queue.Empty:
                    continue
                if kind == "error":
                    raise RuntimeError(f"serial reader failed: {value}")
                latest_sample = (timestamp_s, value)
                row = _row(timestamp_s, line=value, context=context)
                if row["raw"] == "":
                    ignored_count += 1
                writer.writerow(row)
                sample_count += 1
    finally:
        stop.set()
        reader.join(timeout=1.0)
        sounds.close()
        port.close()

    print(f"[marked-capture] rows={sample_count}, packets_without_raw={ignored_count}")


if __name__ == "__main__":
    main()
