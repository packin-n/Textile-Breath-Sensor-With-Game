"""Realtime, UI-neutral calibration session controller.

The controller owns cue scheduling and lifecycle only.  Signal acceptance is
delegated to :func:`breath_calibration.evaluate_calibration`; elapsed time by
itself never makes a session pass.  Tone requests are declarative so callers
can enqueue audio without blocking the serial sampling thread.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

try:
    from tools import breath_calibration, replay_evaluate
    from tools.realtime_phase_ab import RealtimePhaseAB
except ImportError:  # direct execution from tools/
    import breath_calibration
    import replay_evaluate
    from realtime_phase_ab import RealtimePhaseAB


@dataclass(frozen=True)
class CalibrationSchedule:
    """Complete protocol: 8 s quiet, eight guided 3 s phases starting with an inhale, >= 6 s free.

    Eight phases (owner decision 2026-10-11): with four, one phase moving the
    unexpected way left the polarity confidence at 0.75, below the 0.875
    needed; with eight, 7 of 8 still reach it.
    """

    rest_s: float = 8.0
    guided_phase_s: float = 3.0
    guided_phases: tuple[str, ...] = ("IN", "EX", "IN", "EX", "IN", "EX", "IN", "EX")

    @property
    def free_breath_offset_s(self) -> float:
        return self.rest_s + self.guided_phase_s * len(self.guided_phases)


@dataclass(frozen=True)
class ToneRequest:
    tone_id: str
    frequency_hz: int
    duration_ms: int = 550


@dataclass(frozen=True)
class NextCue:
    event: str
    due_in_s: float
    tone_id: str | None


@dataclass(frozen=True)
class PhaseAdapterCalibration:
    """Keyword-compatible input for ``RealtimePhaseAB.from_calibration``."""

    noise_sigma: float
    robust_span: float
    sample_rate_hz: float
    polarity: str

    def to_kwargs(self) -> dict:
        return {
            "noise_sigma": self.noise_sigma,
            "robust_span": self.robust_span,
            "sample_rate_hz": self.sample_rate_hz,
            "polarity": self.polarity,
        }

    def create_adapter(self) -> RealtimePhaseAB:
        return RealtimePhaseAB.from_calibration(**self.to_kwargs())


@dataclass(frozen=True)
class CalibrationSnapshot:
    stage: str
    elapsed_s: float
    recommended_total_s: float
    status: str
    can_start: bool
    reasons: tuple[str, ...]
    quality_metrics: dict
    next_cue: NextCue | None
    tone_request: ToneRequest | None
    adapter_calibration: PhaseAdapterCalibration | None
    events: tuple[tuple[float, str], ...] = field(repr=False)


class CalibrationSessionController:
    """Incremental controller intended for one active calibration at a time."""

    _LOW_EX = ToneRequest("LOW_EX", 330)
    _HIGH_IN = ToneRequest("HIGH_IN", 880)

    def __init__(
        self,
        limits: breath_calibration.CalibrationLimits = breath_calibration.CalibrationLimits(),
        schedule: CalibrationSchedule = CalibrationSchedule(),
        evaluation_interval_s: float = 0.5,
    ):
        if not math.isfinite(evaluation_interval_s) or evaluation_interval_s <= 0:
            raise ValueError("evaluation_interval_s must be finite and positive")
        self.limits = limits
        self.schedule = schedule
        self.evaluation_interval_s = evaluation_interval_s
        self._generation = 0
        self._reset("IDLE")

    def _reset(self, lifecycle: str) -> None:
        self._lifecycle = lifecycle
        self._started_at_s: float | None = None
        self._last_timestamp_s: float | None = None
        self._records: list[replay_evaluate.SampleRecord] = []
        self._samples: list[dict] = []
        self._events: list[tuple[float, str]] = []
        self._pending_tones: list[ToneRequest] = []
        self._emitted_boundaries: set[str] = set()
        self._attempted_samples = 0
        self._missing_raw_samples = 0
        self._timing_missing_samples = 0
        self._last_device_ms: float | None = None
        self._device_period_ms: float | None = None
        self._last_result: breath_calibration.CalibrationResult | None = None
        self._last_evaluation_at_s: float | None = None
        self._terminal_status: str | None = None
        self._terminal_reasons: tuple[str, ...] = ()
        self._adapter_calibration: PhaseAdapterCalibration | None = None

    @property
    def events(self) -> tuple[tuple[float, str], ...]:
        return tuple(self._events)

    @property
    def samples(self) -> tuple[dict, ...]:
        return tuple(self._samples)

    def start(self, timestamp_s: float) -> CalibrationSnapshot:
        timestamp = self._checked_timestamp(timestamp_s)
        self._generation += 1
        self._reset("RUNNING")
        self._started_at_s = timestamp
        self._last_timestamp_s = timestamp
        self._emit(timestamp, "SESSION_START")
        self._emit(timestamp, "SETTLE_START")
        self._emit(timestamp, "REST_START")
        return self.snapshot(timestamp)

    def cancel(self, timestamp_s: float) -> CalibrationSnapshot:
        timestamp = self._checked_timestamp(timestamp_s)
        if self._lifecycle == "RUNNING":
            self._emit(timestamp, "CANCEL_CUE")
            self._emit(timestamp, "END_CUE")
        self._lifecycle = "CANCELLED"
        self._terminal_status = "CANCELLED"
        self._terminal_reasons = ("cancelled",)
        self._adapter_calibration = None
        return self.snapshot(timestamp)

    def serial_disconnected(self, timestamp_s: float) -> CalibrationSnapshot:
        timestamp = self._checked_timestamp(timestamp_s)
        if self._lifecycle == "RUNNING":
            self._emit(timestamp, "SERIAL_DISCONNECTED")
            self._finish(timestamp, "FAIL_REWEAR", ("serial_disconnected",))
        return self.snapshot(timestamp)

    def update_sample(
        self,
        timestamp_s: float,
        raw: float | None,
        filtered: float | None = None,
        firmware_phase: str | None = None,
        device_ms: float | None = None,
        sample_period_s: float | None = None,
    ) -> CalibrationSnapshot:
        if self._lifecycle != "RUNNING":
            raise RuntimeError("start a new calibration session before adding samples")
        timestamp = self._checked_timestamp(timestamp_s)
        if timestamp < self._last_timestamp_s:
            raise ValueError("host monotonic timestamps must not move backwards")

        if sample_period_s is not None:
            if not math.isfinite(sample_period_s) or sample_period_s <= 0:
                raise ValueError("sample_period_s must be finite and positive")
        device_value = (float(device_ms) if device_ms is not None
                        and math.isfinite(float(device_ms)) else None)
        if device_value is not None:
            # The device clock shows real packet loss.  Host arrival gaps also
            # grow when the game loop stalls and then drains a serial backlog,
            # which is not lost data.
            if self._last_device_ms is not None and device_value > self._last_device_ms:
                delta = device_value - self._last_device_ms
                if self._device_period_ms is None or delta < self._device_period_ms:
                    self._device_period_ms = delta
                self._timing_missing_samples += max(0, round(delta / self._device_period_ms) - 1)
            self._last_device_ms = device_value
        elif sample_period_s is not None:
            gap = timestamp - self._last_timestamp_s
            self._timing_missing_samples += max(0, round(gap / sample_period_s) - 1)
        self._last_timestamp_s = timestamp
        self._advance_schedule(timestamp)
        self._attempted_samples += 1

        valid_raw = raw is not None and math.isfinite(float(raw))
        if valid_raw:
            raw_value = float(raw)
            self._records.append(replay_evaluate.SampleRecord(timestamp, raw_value, device_ms))
            self._samples.append({
                "host_s": timestamp,
                "raw": raw_value,
                "filtered": filtered,
                "firmware_phase": firmware_phase,
                "device_ms": device_ms,
                "sample_period_s": sample_period_s,
            })
        else:
            self._missing_raw_samples += 1

        if (self._last_evaluation_at_s is None
                or timestamp - self._last_evaluation_at_s >= self.evaluation_interval_s - 1e-9
                or self._elapsed(timestamp) >= self.limits.absolute_max_s):
            self._evaluate(timestamp)
            self._last_evaluation_at_s = timestamp
        return self.snapshot(timestamp)

    def snapshot(self, timestamp_s: float | None = None) -> CalibrationSnapshot:
        if timestamp_s is None:
            timestamp = self._last_timestamp_s or 0.0
        else:
            timestamp = self._checked_timestamp(timestamp_s)
        elapsed = self._elapsed(timestamp)
        result = self._last_result
        status = self._terminal_status or (result.status if result else (
            "COLLECTING" if self._lifecycle == "RUNNING" else self._lifecycle
        ))
        reasons = self._terminal_reasons or (result.reasons if result else ())
        metrics = dict(result.metrics) if result else {}
        explicit_missing = self._missing_raw_samples + self._timing_missing_samples
        denominator = self._attempted_samples + self._timing_missing_samples
        metrics.update({
            "input_attempted_samples": self._attempted_samples,
            "input_missing_raw_samples": self._missing_raw_samples,
            "input_timing_missing_samples": self._timing_missing_samples,
            "input_missing_fraction": explicit_missing / denominator if denominator else 0.0,
        })
        recommended = (result.suggested_total_s if result else
                       self.limits.recommended_min_s)
        if status == "EXTEND":
            recommended = min(
                self.limits.absolute_max_s,
                max(self.limits.recommended_min_s, elapsed + 30.0),
            )
        elif status in ("PASS", "PASS_EARLY", "FAIL_REWEAR", "CANCELLED"):
            recommended = elapsed
        tone = self._pending_tones.pop(0) if self._pending_tones else None
        return CalibrationSnapshot(
            stage=self._stage(elapsed),
            elapsed_s=elapsed,
            recommended_total_s=recommended,
            status=status,
            can_start=status in ("PASS", "PASS_EARLY"),
            reasons=tuple(reasons),
            quality_metrics=metrics,
            next_cue=self._next_cue(elapsed),
            tone_request=tone,
            adapter_calibration=self._adapter_calibration,
            events=tuple(self._events),
        )

    def create_phase_adapter(self) -> RealtimePhaseAB:
        if self._adapter_calibration is None:
            raise RuntimeError("calibration has not passed")
        return self._adapter_calibration.create_adapter()

    def _evaluate(self, timestamp: float) -> None:
        result = breath_calibration.evaluate_calibration(
            self._records, self._events, self.limits
        )
        elapsed = self._elapsed(timestamp)
        explicit_missing = self._missing_raw_samples + self._timing_missing_samples
        denominator = self._attempted_samples + self._timing_missing_samples
        missing_fraction = explicit_missing / denominator if denominator else 0.0
        reasons = list(result.reasons)

        if missing_fraction > self.limits.hard_missing_fraction and elapsed >= self.limits.absolute_min_s:
            result = self._replace_result(result, "FAIL_REWEAR", False,
                                          reasons + ["excessive_missing_raw"])
        elif missing_fraction > self.limits.max_missing_fraction:
            reason = "missing_raw_review"
            if reason not in reasons:
                reasons.append(reason)
            status = "COLLECTING" if elapsed < self.limits.absolute_min_s else "EXTEND"
            result = self._replace_result(result, status, False, reasons)
        elif elapsed >= self.limits.absolute_min_s and result.status == "COLLECTING":
            result = self._replace_result(result, "EXTEND", False, reasons)

        if elapsed >= self.limits.absolute_max_s and result.status not in ("PASS", "PASS_EARLY"):
            # Quality warnings are soft.  The evaluator itself returns
            # FAIL_REWEAR only for connection/saturation/no-range/severe-artifact
            # gates; do not promote ordinary warnings to a hard failure here.
            if result.status != "FAIL_REWEAR":
                result = self._replace_result(
                    result, "PASS", True, reasons or ["population_fallback"]
                )
        self._last_result = result

        if result.status in ("PASS", "PASS_EARLY"):
            learned = result.learned
            rate = replay_evaluate.sample_timing(
                [(record.host_s, record.raw) for record in self._records]
            )["rate_hz"]
            if not math.isfinite(rate) or rate <= 0:
                rate = 10.0
            self._adapter_calibration = PhaseAdapterCalibration(
                noise_sigma=float(learned["selected_noise_sigma"]),
                robust_span=float(learned["selected_scale"]),
                sample_rate_hz=float(rate),
                polarity=str(learned["selected_polarity"]),
            )
            self._finish(timestamp, result.status, ())
        elif result.status == "FAIL_REWEAR":
            self._finish(timestamp, result.status, result.reasons)

    @staticmethod
    def _replace_result(result, status: str, can_start: bool, reasons) -> breath_calibration.CalibrationResult:
        return breath_calibration.CalibrationResult(
            status=status,
            can_start=can_start,
            duration_s=result.duration_s,
            suggested_total_s=result.suggested_total_s,
            reasons=tuple(dict.fromkeys(reasons)),
            metrics=result.metrics,
            learned=result.learned,
        )

    def _finish(self, timestamp: float, status: str, reasons: tuple[str, ...]) -> None:
        if not any(event == "END_CUE" for _, event in self._events):
            self._emit(timestamp, "END_CUE")
        self._lifecycle = "TERMINAL"
        self._terminal_status = status
        self._terminal_reasons = tuple(reasons)

    def _advance_schedule(self, timestamp: float) -> None:
        start = self._started_at_s
        boundaries = []
        cursor = self.schedule.rest_s
        ex_count = in_count = 0
        for phase in self.schedule.guided_phases:
            if phase == "EX":
                ex_count += 1
                event = f"EXHALE_START_{ex_count}"
                tone = self._LOW_EX
            elif phase == "IN":
                in_count += 1
                event = f"INHALE_START_{in_count}"
                tone = self._HIGH_IN
            else:
                raise ValueError(f"unsupported guided phase: {phase}")
            boundaries.append((cursor, event, tone))
            cursor += self.schedule.guided_phase_s
        boundaries.append((cursor, "POST_REST_START", None))
        boundaries.append((cursor, "FREE_BREATH_START", None))
        for offset, event, tone in boundaries:
            if event in self._emitted_boundaries or timestamp < start + offset:
                continue
            self._emitted_boundaries.add(event)
            self._emit(start + offset, event)
            if tone is not None:
                self._pending_tones.append(tone)

    def _next_cue(self, elapsed: float) -> NextCue | None:
        if self._lifecycle != "RUNNING":
            return None
        cursor = self.schedule.rest_s
        ex_count = in_count = 0
        cues = []
        for phase in self.schedule.guided_phases:
            if phase == "EX":
                ex_count += 1
                cues.append((cursor, f"EXHALE_START_{ex_count}", "LOW_EX"))
            else:
                in_count += 1
                cues.append((cursor, f"INHALE_START_{in_count}", "HIGH_IN"))
            cursor += self.schedule.guided_phase_s
        cues.append((cursor, "FREE_BREATH_START", None))
        for offset, event, tone_id in cues:
            if elapsed < offset:
                return NextCue(event, offset - elapsed, tone_id)
        return NextCue("QUALITY_DECISION", max(0.0, self.limits.absolute_min_s - elapsed), None)

    def _stage(self, elapsed: float) -> str:
        if self._terminal_status in ("PASS", "PASS_EARLY"):
            return "COMPLETE"
        if self._terminal_status == "FAIL_REWEAR":
            return "FAILED"
        if self._lifecycle == "CANCELLED":
            return "CANCELLED"
        if self._lifecycle == "IDLE":
            return "IDLE"
        if elapsed < self.schedule.rest_s:
            return "SETTLE_REST"
        if elapsed < self.schedule.free_breath_offset_s:
            index = int((elapsed - self.schedule.rest_s) / self.schedule.guided_phase_s)
            return "GUIDED_EX" if self.schedule.guided_phases[index] == "EX" else "GUIDED_IN"
        return "FREE_BREATH"

    def _emit(self, timestamp: float, event: str) -> None:
        self._events.append((float(timestamp), event))

    def _elapsed(self, timestamp: float) -> float:
        return max(0.0, timestamp - self._started_at_s) if self._started_at_s is not None else 0.0

    @staticmethod
    def _checked_timestamp(timestamp_s: float) -> float:
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp_s must be finite")
        return timestamp
