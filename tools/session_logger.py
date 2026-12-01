"""Nonblocking, privacy-minimal telemetry for one game process.

The realtime/game thread only formats dictionaries and calls ``put_nowait``.
One writer thread owns the CSV handle and flushes every row so an abnormal
process exit loses as little queued data as the operating system permits.
"""

from __future__ import annotations

import atexit
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time


CSV_FIELDS = (
    "row_type", "event_name", "host_monotonic", "utc", "device_ms",
    "sample_id", "epoch", "sample_time_s", "time_basis", "timing_valid", "gap_before",
    "raw", "filtered", "amp", "firmware_phase", "stable_phase",
    "stable_confidence", "stable_normalized_slope", "stable_normalized_amp",
    "stable_robust_span", "confidence_ok", "selected_source",
    "run_id", "run_state", "target_time_s", "cycle",
    "stable_available", "stable_unavailable_reason", "calibration_stage",
    "calibration_status", "app_state", "game_mode", "target_phase",
    "character_y", "control_fraction_raw", "character_velocity", "challenge_time", "score",
    "visual_response", "visual_scale",
    "serial_line", "details_json",
)

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9_-]+")


def sanitize_identifier(value, default="anonymous", max_length=48):
    """Return a path-safe study code; never reuse user text as a path."""

    cleaned = _UNSAFE_FILENAME.sub("_", str(value or "").strip()).strip("_-")
    return (cleaned[:max_length] or default)


def _finite_or_blank(value):
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


class SessionLogger:
    """Asynchronously persist samples/events and build a non-clinical summary."""

    def __init__(
        self,
        log_dir="logs",
        participant_id="anonymous",
        wear_id="",
        preload_percent=None,
        session_note="",
        extra_metadata=None,
        clock=time.monotonic,
        utc_now=lambda: datetime.now(timezone.utc),
        queue_size=10000,
    ):
        self.clock = clock
        self.utc_now = utc_now
        self.started_monotonic = float(clock())
        self.started_utc = utc_now()
        self.participant_id = sanitize_identifier(participant_id)
        self.wear_id = sanitize_identifier(wear_id, default="") if wear_id else ""
        self.preload_percent = preload_percent
        self.session_note = str(session_note or "")
        self.extra_metadata = dict(extra_metadata or {})
        stamp = self.started_utc.astimezone(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        base = f"{self.participant_id}_{stamp}_game_session"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / f"{base}.csv"
        self.summary_path = self.log_dir / f"{base}_summary.json"

        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        self._writer.writeheader()
        self._file.flush()
        self._queue = queue.Queue(maxsize=queue_size)
        self._sentinel = object()
        self._thread = threading.Thread(target=self._writer_loop, name="session-log-writer", daemon=True)
        self._lock = threading.Lock()
        self._closed = False
        self._writer_error = None
        self._dropped_log_rows = 0
        self._dropped_sample_rows = 0
        self._dropped_event_rows = 0
        self._sample_count = 0
        self._missing_raw_samples = 0
        self._previous_device_ms = None
        self._device_deltas_ms = []
        self._event_count = 0
        self._cancellations = 0
        self._abnormalities = []
        self._mode_durations = {}
        self._source_durations = {"RAW": 0.0, "STABLE": 0.0, "UNAVAILABLE": 0.0}
        self._last_observed_at = self.started_monotonic
        self._last_app_state = "menu"
        self._last_source = "RAW"
        self._calibration = {}
        self._challenge_result = {}
        self._challenge_runs = []  # every Challenge result of the session, in order (pre-rhythm builds)
        self._rhythm_runs = []     # every evaluated Challenge run (core.rhythm, its metrics version in each result)
        self._old_excepthook = None
        self._thread.start()
        atexit.register(self.close)

    def install_exception_hook(self):
        """Close readable files before delegating an uncaught exception."""

        if self._old_excepthook is not None:
            return
        self._old_excepthook = sys.excepthook

        def hook(exc_type, exc_value, traceback):
            self.close(abnormal_reason=f"{exc_type.__name__}: {exc_value}")
            self._old_excepthook(exc_type, exc_value, traceback)

        sys.excepthook = hook

    def _timestamp_fields(self, timestamp=None):
        host = float(self.clock() if timestamp is None else timestamp)
        return host, self.utc_now().astimezone(timezone.utc).isoformat()

    def _enqueue(self, row):
        if self._closed:
            return False
        try:
            self._queue.put_nowait(row)
            return True
        except queue.Full:
            with self._lock:
                self._dropped_log_rows += 1
                if row.get("row_type") == "sample":
                    self._dropped_sample_rows += 1
                else:
                    self._dropped_event_rows += 1
                if "LOGGER_OVERFLOW" not in self._abnormalities:
                    self._abnormalities.append("LOGGER_OVERFLOW")
            return False

    def log_sample(self, sample, timestamp=None):
        host, utc = self._timestamp_fields(timestamp)
        row = {field: "" for field in CSV_FIELDS}
        row.update({key: _finite_or_blank(value) for key, value in sample.items() if key in CSV_FIELDS})
        row.update(row_type="sample", host_monotonic=f"{host:.9f}", utc=utc)
        with self._lock:
            self._sample_count += 1
            if sample.get("raw") is None:
                self._missing_raw_samples += 1
            device_ms = sample.get("device_ms")
            if device_ms is not None and self._previous_device_ms is not None:
                delta = float(device_ms) - self._previous_device_ms
                if delta > 0:
                    self._device_deltas_ms.append(delta)
            if device_ms is not None:
                self._previous_device_ms = float(device_ms)
        return self._enqueue(row)

    def log_event(self, event_name, timestamp=None, **details):
        host, utc = self._timestamp_fields(timestamp)
        row = {field: "" for field in CSV_FIELDS}
        for field in CSV_FIELDS:
            if field in details and field != "details_json":
                row[field] = _finite_or_blank(details[field])
        extra = {key: value for key, value in details.items() if key not in CSV_FIELDS}
        row.update(
            row_type="event",
            event_name=str(event_name),
            host_monotonic=f"{host:.9f}",
            utc=utc,
            details_json=json.dumps(extra, ensure_ascii=False, sort_keys=True, default=str) if extra else "",
        )
        with self._lock:
            self._event_count += 1
            if event_name in ("CALIBRATION_CANCEL", "MODE_CANCEL"):
                self._cancellations += 1
            if event_name in ("SERIAL_ERROR", "SERIAL_DISCONNECTED", "LOGGER_OVERFLOW"):
                self._abnormalities.append(str(event_name))
        return self._enqueue(row)

    def observe_state(self, app_state, selected_source, timestamp=None):
        """Accumulate wall durations without emitting per-frame rows."""

        now = float(self.clock() if timestamp is None else timestamp)
        with self._lock:
            dt = max(0.0, now - self._last_observed_at)
            self._mode_durations[self._last_app_state] = self._mode_durations.get(self._last_app_state, 0.0) + dt
            source = self._last_source if self._last_source in self._source_durations else "UNAVAILABLE"
            self._source_durations[source] += dt
            self._last_observed_at = now
            self._last_app_state = str(app_state)
            self._last_source = selected_source if selected_source in self._source_durations else "UNAVAILABLE"

    def set_calibration_result(self, snapshot):
        if snapshot is None:
            return
        adapter = snapshot.adapter_calibration
        params = adapter.to_kwargs() if adapter is not None else None
        with self._lock:
            self._calibration = {
                "status": snapshot.status,
                "elapsed_s": snapshot.elapsed_s,
                "reasons": list(snapshot.reasons),
                "quality_metrics": dict(snapshot.quality_metrics),
                "adapter_parameters": params,
            }

    def set_rhythm_result(self, evaluation: dict):
        """One evaluated run (complete or cancelled): its target, final state and timing summary."""
        with self._lock:
            self._rhythm_runs.append({key: evaluation.get(key) for key in (
                "pipeline", "run_id", "pattern", "final_state", "target", "input_sources", "summary")})

    def set_challenge_result(self, breakdown, outcome=None, schedule=None):
        with self._lock:
            self._challenge_result = {
                "breakdown": dict(breakdown or {}),
                "outcome": outcome,
                "schedule": schedule,
            }
            self._challenge_runs.append(self._challenge_result)

    def _writer_loop(self):
        try:
            while True:
                row = self._queue.get()
                if row is self._sentinel:
                    return
                self._writer.writerow(row)
                self._file.flush()
        except Exception as exc:
            self._writer_error = f"{type(exc).__name__}: {exc}"

    def close(self, abnormal_reason=None):
        with self._lock:
            if self._closed:
                return
            now = float(self.clock())
            dt = max(0.0, now - self._last_observed_at)
            self._mode_durations[self._last_app_state] = self._mode_durations.get(self._last_app_state, 0.0) + dt
            source = self._last_source if self._last_source in self._source_durations else "UNAVAILABLE"
            self._source_durations[source] += dt
            self._last_observed_at = now
            if abnormal_reason:
                self._abnormalities.append(str(abnormal_reason))
            self._closed = True
        # The producer is stopped now, so a blocking sentinel cannot stall the
        # game loop and guarantees queued rows precede summary generation.
        if self._thread.is_alive():
            self._queue.put(self._sentinel)
            self._thread.join(timeout=5.0)
        self._file.flush()
        self._file.close()

        nominal_period_ms = min(self._device_deltas_ms) if self._device_deltas_ms else None
        estimated_dropped_packets = (
            sum(max(0, round(delta / nominal_period_ms) - 1) for delta in self._device_deltas_ms)
            if nominal_period_ms else 0
        )
        calibration_timing_missing = (
            self._calibration.get("quality_metrics", {}).get("input_timing_missing_samples", 0)
        )
        summary = {
            "schema_version": 3,
            "metadata": {
                "participant_id": self.participant_id,
                "wear_id": self.wear_id,
                "preload_percent": self.preload_percent,
                "session_note": self.session_note,
                **self.extra_metadata,
            },
            "files": {"csv": self.csv_path.name, "summary": self.summary_path.name},
            "started_utc": self.started_utc.astimezone(timezone.utc).isoformat(),
            "duration_s": max(0.0, self._last_observed_at - self.started_monotonic),
            "samples": {
                "submitted": self._sample_count,
                "written": self._sample_count - self._dropped_sample_rows,
                "missing_raw": self._missing_raw_samples,
                "nominal_device_period_ms": nominal_period_ms,
                "estimated_dropped_packets": estimated_dropped_packets,
                "calibration_timing_missing": calibration_timing_missing,
                "dropped_log_rows": self._dropped_log_rows,
            },
            "events_submitted": self._event_count,
            "events_written": self._event_count - self._dropped_event_rows,
            "calibration": self._calibration,
            "mode_durations_s": self._mode_durations,
            "phase_source_durations_s": self._source_durations,
            "challenge": self._challenge_result,  # last run (kept for older readers)
            "challenge_runs": self._challenge_runs,
            "rhythm_runs": self._rhythm_runs,
            "cancellations": self._cancellations,
            "abnormalities": self._abnormalities,
            "writer_error": self._writer_error,
            "interpretation": "Research/game telemetry only; not a clinical accuracy measure.",
        }
        temporary = self.summary_path.with_suffix(self.summary_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.summary_path)
