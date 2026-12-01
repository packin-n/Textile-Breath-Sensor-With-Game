"""Main-loop bridge between serial packets and CalibrationSessionController."""

import time

from tools.calibration_session import CalibrationSessionController


class CalibrationRuntime:
    """Own one resettable calibration attempt without inventing samples."""

    def __init__(self, controller_factory=CalibrationSessionController, clock=time.monotonic):
        self.controller_factory = controller_factory
        self.clock = clock
        self.controller = None
        self.snapshot = None
        self.mode = "IDLE"
        self.live = False
        self.last_packet_sequence = 0
        self.tone_submit = None
        self.adapter_applied = False
        self.started_at = None

    def start(self, reader, tone_submit=None):
        """Reset every session field; keyboard mode remains explicitly unavailable."""

        self.controller = None
        self.snapshot = None
        self.live = False
        self.adapter_applied = False
        self.tone_submit = tone_submit
        self.started_at = self.clock()
        self.last_packet_sequence = getattr(reader, "packet_sequence", 0) if reader else 0
        if reader is None:
            self.mode = "SIMULATION_UNAVAILABLE"
            return None
        self.controller = self.controller_factory()
        self.snapshot = self.controller.start(self.started_at)
        self.mode = "WAITING_FOR_SERIAL"
        return self.snapshot

    def cancel(self):
        if self.controller is not None:
            self.snapshot = self.controller.cancel(self.clock())
        self.mode = "CANCELLED"
        self.live = False
        return self.snapshot

    def update(self, reader):
        if self.controller is None:
            return self.snapshot
        if reader is None:
            self.mode = "SIMULATION_UNAVAILABLE"
            return self.snapshot
        if self.snapshot is not None and self.snapshot.status in (
            "PASS", "PASS_EARLY", "FAIL_REWEAR", "CANCELLED"
        ):
            # Terminal attempts are immutable. New serial packets belong only
            # to a fresh attempt started explicitly with R/re-entry.
            return self.snapshot
        if getattr(reader, "packet_sequence", 0) != self.last_packet_sequence:
            # Every packet since the last update, once each (the reader may have
            # drained several lines in one frame); readers without a packet
            # history give only their latest packet.
            if hasattr(reader, "packets_since"):
                packets = reader.packets_since(self.last_packet_sequence)
            else:
                packets = [reader.latest_packet] if reader.latest_packet is not None else []
            self.last_packet_sequence = reader.packet_sequence
            for packet in packets:
                if self.snapshot is not None and self.snapshot.status in (
                    "PASS", "PASS_EARLY", "FAIL_REWEAR", "CANCELLED"
                ):
                    break  # the attempt ended within this batch; later packets belong to no attempt
                try:
                    self.snapshot = self.controller.update_sample(
                        timestamp_s=packet["host_s"],
                        raw=packet.get("raw"),
                        filtered=packet.get("filtered"),
                        firmware_phase=packet.get("firmware_phase"),
                        device_ms=packet.get("device_ms"),
                        sample_period_s=packet.get("sample_period_s"),
                    )
                    if packet.get("raw") is not None:
                        # Opening the port resets the NodeMCU; its boot output
                        # arrives as garbage lines with no data.  Only a real
                        # sample ends the start-up grace period below.
                        self.live = True
                        self.mode = "LIVE"
                    self._handle_snapshot(reader)
                except Exception:
                    # A malformed integration packet fails safe and never feeds
                    # a fabricated replacement sample.
                    self.snapshot = self.controller.serial_disconnected(self.clock())
                    self.mode = "SERIAL_ERROR"
                    self.live = False
            return self.snapshot
        if not reader.is_alive():
            if not self.live and self.started_at is not None and self.clock() - self.started_at < 2.0:
                self.snapshot = self.controller.snapshot(self.clock())
                return self.snapshot
            if self.snapshot is None or self.snapshot.status not in (
                "PASS", "PASS_EARLY", "FAIL_REWEAR", "CANCELLED"
            ):
                self.snapshot = self.controller.serial_disconnected(self.clock())
                self.mode = "SERIAL_DISCONNECTED"
                self.live = False
            return self.snapshot
        self.snapshot = self.controller.snapshot(self.clock())
        self._handle_snapshot(reader)
        return self.snapshot

    def _handle_snapshot(self, reader):
        if self.snapshot is None:
            return
        if self.snapshot.tone_request is not None and self.tone_submit is not None:
            self.tone_submit(self.snapshot.tone_request.tone_id)
        if self.snapshot.can_start and not self.adapter_applied:
            reader.replace_phase_adapter(self.controller.create_phase_adapter())
            self.adapter_applied = True
