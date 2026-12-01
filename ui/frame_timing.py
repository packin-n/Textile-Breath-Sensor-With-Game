"""Find where a slow game frame spent its time.

Participants saw 1.5-4 s freezes during Fit Check that did not reproduce
headlessly.  The game loop marks section boundaries; a frame longer than
``threshold_s`` is reported with each section's duration.  ``wait_s`` is the
time between the previous frame's flip and this frame's start (inside
``clock.tick`` or the operating system, e.g. while a window is dragged), so a
stall there lies outside the game's own code.
"""

from __future__ import annotations

import statistics
import time


class FrameTimer:
    def __init__(self, threshold_s: float = 0.25, clock=time.perf_counter):
        self.threshold_s = float(threshold_s)
        self.clock = clock
        self._previous_end = None
        self._frame_start = None
        self._last_mark = None
        self._sections: dict[str, float] = {}
        self.frames = 0
        self.stalls = 0
        self.worst_s = 0.0

    def begin(self) -> None:
        now = self.clock()
        self._sections = {"wait_s": 0.0 if self._previous_end is None
                          else now - self._previous_end}
        self._frame_start = self._previous_end if self._previous_end is not None else now
        self._last_mark = now

    def mark(self, name: str) -> None:
        if self._last_mark is None:
            return
        now = self.clock()
        key = f"{name}_s"
        self._sections[key] = self._sections.get(key, 0.0) + (now - self._last_mark)
        self._last_mark = now

    def end(self) -> dict | None:
        """Close the frame; return the section breakdown if it was a stall."""
        if self._last_mark is None:
            return None
        now = self.clock()
        frame_s = now - self._frame_start
        self._previous_end = now
        self._last_mark = None
        self.frames += 1
        self.worst_s = max(self.worst_s, frame_s)
        if frame_s < self.threshold_s:
            return None
        self.stalls += 1
        sections = {key: round(value, 4) for key, value in self._sections.items()}
        slowest = max(sections, key=sections.get) if sections else ""
        return {"frame_s": round(frame_s, 4), "slowest_section": slowest, **sections}


class LatencyMeter:
    """Software latency of belt samples (plan M5): when each sample reached the screen.

    Each frame the character control reports the exact samples its shown value
    interpolates between (``AmplitudeControl.left_key`` / ``right_key`` /
    ``right_weight``).  Per sample:

    * *drawn* - the flip of the first frame whose shown value used the sample's
      estimate with a non-zero weight;
    * *playout target* - the flip of the first frame whose playout time had
      reached the sample (the sample is the interpolation's left end or the held
      value): the character's target height equals the sample's estimate.  With
      display smoothing (``display_smoothing_s`` > 0) the drawn height approaches
      that target exponentially with this time constant, so the target time is
      not the time the height is fully shown.

    A sample is finished when it can no longer be shown: the playout time has
    passed it (an older key than the frame's left end) or the session ends.  A
    frame that does not use the control (keys drive, pause) finishes nothing.
    Latencies run from the moment the game read the sample's line (``read_*``:
    processing, filters and playout) and from the sample's belt time mapped to
    PC time with the least-delayed arrival of its epoch (``sample_*``: adds port
    buffering and the wait for the next read).  Neither includes the constant
    transport delay nor the display's photon latency (out of scope).  Times are
    ``time.perf_counter`` (``time.monotonic`` ticks in 15.6 ms on Windows).
    """

    def __init__(self, display_smoothing_s: float = 0.0, max_pending: int = 256):
        self.display_smoothing_s = float(display_smoothing_s)
        self.max_pending = max_pending
        self._pending: dict = {}      # key -> [read_s, epoch, belt_s, drawn flip, target flip]
        self._done: list[tuple] = []  # (read_s, epoch, belt_s, drawn flip or None, target flip or None)

    def _finish(self, key) -> None:
        self._done.append(tuple(self._pending.pop(key)))

    def arrived(self, key, read_s: float, epoch=None, sample_time_s=None) -> None:
        self._pending[key] = [read_s, epoch, sample_time_s, None, None]
        while len(self._pending) > self.max_pending:
            self._finish(next(iter(self._pending)))  # far older than anything the control keeps

    def shown(self, flip_s: float, left_key=None, right_key=None, right_weight: float = 0.0) -> None:
        """A frame using the control flipped; its value interpolated ``left_key`` .. ``right_key``."""
        if right_key is not None and right_weight > 0 and right_key in self._pending:
            item = self._pending[right_key]
            item[3] = item[3] if item[3] is not None else flip_s
        if left_key is None:
            return
        for key in [k for k in self._pending if k < left_key]:
            self._finish(key)  # the playout passed it: it can no longer be shown
        if left_key in self._pending:
            item = self._pending[left_key]
            if right_weight < 1.0 and item[3] is None:
                item[3] = flip_s
            item[4] = item[4] if item[4] is not None else flip_s

    @staticmethod
    def _stats(values) -> dict | None:
        if not values:
            return None
        ordered = sorted(values)
        return {"median_ms": round(1000 * statistics.median(ordered), 1),
                "p95_ms": round(1000 * ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 1),
                "max_ms": round(1000 * ordered[-1], 1)}

    def summary(self) -> dict:
        """Every sample seen, including the ones still pending (session end)."""
        items = self._done + [tuple(item) for item in self._pending.values()]
        offsets = {}
        for read_s, epoch, belt_s, _d, _t in items:
            if epoch is not None and belt_s is not None:
                offsets[epoch] = min(read_s - belt_s, offsets.get(epoch, read_s - belt_s))
        drawn = [i for i in items if i[3] is not None]
        target = [i for i in items if i[4] is not None]

        def since(item, flip):  # (from line read, from belt time) to the given flip
            read_s, epoch, belt_s = item[:3]
            belt = belt_s + offsets[epoch] if epoch is not None and belt_s is not None else None
            return flip - read_s, (None if belt is None else flip - belt)

        return {
            "samples": len(items),
            "drawn": len(drawn),
            "at_playout_target": len(target),
            "drawn_not_at_target": sum(1 for i in drawn if i[4] is None),
            "not_drawn": len(items) - len(drawn),
            "display_smoothing_s": self.display_smoothing_s,
            "read_to_drawn": self._stats([since(i, i[3])[0] for i in drawn]),
            "read_to_playout_target": self._stats([since(i, i[4])[0] for i in target]),
            "sample_to_drawn": self._stats([v for v in (since(i, i[3])[1] for i in drawn) if v is not None]),
            "sample_to_playout_target": self._stats([v for v in (since(i, i[4])[1] for i in target)
                                                     if v is not None]),
        }
