"""Sample identity and time for the belt stream (plan M1, ``device-time-v1``).

Every belt packet gets a sample ID and a device epoch, and the time used for
detection comes from the belt's own clock (``ms`` field), not from when the PC
happened to read the line.  This makes detection independent of frame rate and
USB batching (plan rule 1).

Policy:

* A device timestamp equal to the previous one is a duplicate and is dropped.
* A device timestamp lower than the previous one starts a new epoch (device
  reset or reordering); detector history must be reset, and no interval spans
  the boundary.
* A forward jump larger than 1.5 nominal periods records the missing samples
  as a gap before this sample.
* Packets without a device timestamp are marked ``time_basis = "host"`` and
  ``timing_valid = False``: their PC arrival time depends on frame rate and
  batching, so they are logged but never fed to the detector (rules 1 and 6).
  They do not change the device epoch or the gap count.
"""

from __future__ import annotations

from dataclasses import dataclass

NOMINAL_PERIOD_S = 0.1  # firmware sample period (10 Hz)


@dataclass(frozen=True)
class SampleStamp:
    sample_id: int
    epoch: int
    sample_time_s: float      # device time within the epoch (host arrival time when time_basis == "host")
    time_basis: str           # "device" or "host"
    timing_valid: bool        # False: no device time, keep out of detection
    new_epoch: bool           # this sample starts a new epoch: reset detector history
    gap_before: int           # samples missing just before this one


class SampleClock:
    """Assigns sample IDs, epochs and detection time to incoming packets, in arrival order."""

    def __init__(self, nominal_period_s: float = NOMINAL_PERIOD_S):
        self.nominal_period_s = nominal_period_s
        self.epoch = 0
        self.next_id = 0
        self.last_device_ms: float | None = None
        self.duplicates = 0
        self.missing = 0
        self._seen_any = False

    def stamp(self, device_ms: float | None, host_s: float) -> SampleStamp | None:
        """Stamp one packet; None for a duplicate that must be dropped."""
        new_epoch, gap = not self._seen_any, 0
        if device_ms is None:
            basis, sample_time = "host", float(host_s)
        else:
            basis, sample_time = "device", float(device_ms) / 1000.0
            if self.last_device_ms is not None:
                if device_ms == self.last_device_ms:
                    self.duplicates += 1
                    return None
                if device_ms < self.last_device_ms:
                    self.epoch += 1
                    new_epoch = True
                else:
                    steps = (device_ms - self.last_device_ms) / (self.nominal_period_s * 1000.0)
                    if steps > 1.5:
                        gap = int(round(steps)) - 1
                        self.missing += gap
            self.last_device_ms = float(device_ms)
        if basis == "host":
            new_epoch = False  # a timestamp-less packet starts nothing
        else:
            self._seen_any = True
        stamp = SampleStamp(self.next_id, self.epoch, sample_time, basis, basis == "device", new_epoch, gap)
        self.next_id += 1
        return stamp
