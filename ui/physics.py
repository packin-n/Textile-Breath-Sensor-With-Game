"""Frame-rate independent player motion.

The sensor phase expresses an intended direction, while ``velocity_y``
expresses what the player is actually doing on screen.  Keeping those two
concepts separate makes the short reversal transient visible and testable.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class VerticalMotion:
    y: float
    velocity_y: float


@dataclass(frozen=True)
class ZenPose:
    """A calm, center-anchored response to a detected phase."""

    y: float
    radius: int
    aura_radius: int


def step_zen_response(current: float, phase: int, signal_level: float, dt: float) -> float:
    """Smooth a visible interaction response without estimating lung volume.

    The frozen phase supplies direction.  The nuisance-normalized sensor level
    only modulates visual range.  Neutral/low-confidence output slowly returns
    toward centre instead of freezing or jumping.
    """
    current = max(0.0, min(1.0, current))
    level = max(0.0, min(1.0, signal_level))
    if phase == 1:
        target, rate = 0.72 + 0.23 * level, 1.8
    elif phase == 0:
        target, rate = 0.28 - 0.18 * level, 1.8
    else:
        target, rate = 0.5, 0.6
    blend = 1.0 - math.exp(-rate * max(0.0, min(dt, 0.1)))
    return max(0.0, min(1.0, current + (target - current) * blend))


ZEN_SCALE_MIN = 0.60     # fully contracted body scale (was 0.76)
ZEN_SCALE_RANGE = 1.44   # contracted -> expanded span (was 0.72): up to 2.04x
ZEN_TRAVEL_RADII = 2.0   # total vertical travel in base radii (was ~0.6)
ZEN_LEVEL_GAIN = 0.70    # centred normalized amplitude -> response (amplitude control)
ZEN_CENTRE_TAU_S = 8.0   # running centre removes posture/baseline drift


def zen_scale(response: float) -> float:
    """Body scale for a Zen response; logged as ``visual_scale``."""
    return ZEN_SCALE_MIN + ZEN_SCALE_RANGE * max(0.0, min(1.0, response))


def zen_response_from_level(level: float, centre: float = 0.0,
                            gain: float = ZEN_LEVEL_GAIN) -> float:
    """Map exhale-positive normalized amplitude to a Zen response (1 = inhaled).

    Used with ``--control amplitude`` so Zen follows the breath signal
    directly instead of waiting for the phase decision.  The amplitude is an
    interaction mapping, not a lung-volume estimate.
    """
    return max(0.0, min(1.0, 0.5 - gain * (float(level) - float(centre))))


class ZenAmplitudeResponse:
    """Zen response from the playout amplitude, re-centred on recent breathing.

    Free breathing in Zen often starts with a posture change, and the
    detector's 30 s baseline lags it, so the raw level can sit far from zero
    for tens of seconds.  An ``centre_tau_s`` running mean (high-pass corner
    about 0.02 Hz, well below breathing at >= 0.1 Hz) keeps the character
    breathing around its neutral size instead of saturating.
    """

    def __init__(self, gain: float = ZEN_LEVEL_GAIN, centre_tau_s: float = ZEN_CENTRE_TAU_S):
        self.gain = float(gain)
        self.centre_tau_s = max(1e-3, float(centre_tau_s))
        self.centre = None

    def update(self, level: float, dt: float) -> float:
        level = float(level)
        if self.centre is None:
            self.centre = level
        else:
            blend = 1.0 - math.exp(-max(0.0, min(dt, 0.1)) / self.centre_tau_s)
            self.centre += (level - self.centre) * blend
        return zen_response_from_level(level, self.centre, self.gain)


def zen_pose_from_response(center_y: float, response: float, t: float, base_radius: int = 30) -> ZenPose:
    """Render a continuous, clearly visible Zen expansion/contraction.

    Inhale (response -> 1) grows the body and lifts it; exhale shrinks it and
    lets it sink.  Travel is ``ZEN_TRAVEL_RADII`` base radii in total.
    """
    response = max(0.0, min(1.0, response))
    pulse = math.sin(t * 1.6) * 1.2
    radius = max(14, round(base_radius * zen_scale(response) + pulse))
    offset = ((0.5 - response) * ZEN_TRAVEL_RADII * base_radius
              + math.sin(t * 1.1) * 1.2)
    return ZenPose(center_y + offset, radius, radius + 18 + round(response * 10))


def target_vertical_velocity(phase: int, breath: float, base_speed: float = 260.0) -> float:
    """Return the requested screen velocity for a detected breath phase.

    Pygame's Y axis increases downwards, so inhale is negative.  Breath only
    changes the speed within a narrow range because the current normalized ADC
    value is not a validated measure of lung volume.
    """

    strength = 0.72 + 0.28 * max(0.0, min(1.0, breath))
    if phase == 1:
        return -base_speed * strength
    if phase == 0:
        return base_speed * strength
    return 0.0


def step_vertical_motion(
    y: float,
    velocity_y: float,
    phase: int,
    breath: float,
    dt: float,
    min_y: float,
    max_y: float,
    response_rate: float = 8.0,
    base_speed: float = 260.0,
) -> VerticalMotion:
    """Approach a phase-defined velocity exponentially and enforce bounds.

    ``response_rate=8`` reverses equal and opposite target velocities in about
    0.09 seconds (ln(2) / rate), comfortably inside the 0.6 second UX limit,
    while avoiding an instantaneous visual snap.
    """

    dt = max(0.0, min(dt, 0.1))
    target = target_vertical_velocity(phase, breath, base_speed)
    blend = 1.0 - math.exp(-response_rate * dt)
    velocity_y += (target - velocity_y) * blend
    new_y = y + velocity_y * dt

    if new_y <= min_y:
        return VerticalMotion(min_y, 0.0)
    if new_y >= max_y:
        return VerticalMotion(max_y, 0.0)
    return VerticalMotion(new_y, velocity_y)


def motion_name(velocity_y: float, deadzone: float = 8.0) -> str:
    if velocity_y < -deadzone:
        return "UP"
    if velocity_y > deadzone:
        return "DOWN"
    return "LEVEL"


def zen_pose(center_y: float, phase: int, signal_level: float, t: float, base_radius: int = 30) -> ZenPose:
    """Animate normalized sensor amplitude without claiming it is lung volume."""

    level = max(0.0, min(1.0, signal_level))
    pulse = math.sin(t * 2.0) * 1.5
    if phase == 1:
        radius = base_radius + round(5 + level * 4 + pulse)
        offset = -8 - level * 5
    elif phase == 0:
        radius = base_radius - round(3 + level * 2 - pulse * 0.4)
        offset = 7 + level * 3
    else:
        radius = base_radius + round(pulse)
        offset = math.sin(t * 1.2) * 2
    return ZenPose(center_y + offset, max(20, radius), max(30, radius + 16 + round(level * 3)))


CUSHION_FRACTION = 0.15  # soft zone at each end of the travel, as a share of the travel


def cushion(y: float, lo: float, hi: float, margin: float) -> float:
    """Soft limit (plan M5): identity in the middle, approaches ``lo`` / ``hi`` without reaching past them.

    Inside ``[lo + margin, hi - margin]`` the height is unchanged; beyond it the
    excess is compressed exponentially, continuous in value and slope, so a big
    breath slows the character near the route edge instead of stopping it hard.
    """
    margin = max(1e-9, min(margin, (hi - lo) / 2))
    top, bottom = lo + margin, hi - margin
    if y > bottom:
        return bottom + margin * (1.0 - math.exp(-(y - bottom) / margin))
    if y < top:
        return top - margin * (1.0 - math.exp(-(top - y) / margin))
    return y


class AmplitudeControl:
    """Challenge character control: height follows the breath signal (plan M5).

    The only belt control (phase-velocity control was removed: equal up/down
    speeds over unequal phases drift the character).  The frozen detector's normalized amplitude (detrended /
    robust span) is pushed once per sensor sample.  A running median over the
    latest ``median_samples`` removes single-sample spikes, then a straight
    line fitted over the last ``fit_window_s`` gives the value at the newest
    sample.  The fit averages ADC quantization noise and never sticks on a
    plateau (a median alone holds, then jumps: participants saw stop-and-go),
    and follows a steady breath with only the median's one-sample lag.

    Rendering uses a fixed playout delay (as video players do): the displayed
    height is the median signal ``delay_s`` in the past, linearly interpolated
    between the two samples around that moment.  Chasing each new 10 Hz
    sample instead makes the speed pulse ten times a second, which
    participants saw as stutter.  Sample times come from the device clock
    (100 ms) aligned to the host clock via the least-delayed arrival, so USB
    arrival jitter does not reach the screen.  ``smoothing_s`` adds optional
    exponential smoothing on top.

    Raw increase is EX, so positive amplitude moves the character down,
    matching the route (EX runs top to bottom).  The amplitude is an
    interaction mapping, not a lung-volume estimate.
    """

    def __init__(self, median_samples: int = 3, smoothing_s: float = 0.0,
                 gain: float = 0.40, delay_s: float = 0.13, fit_window_s: float = 1.0):
        self.median_samples = max(1, int(median_samples))
        self.fit_window_s = max(0.0, float(fit_window_s))
        self.smoothing_s = max(0.0, float(smoothing_s))
        self.gain = float(gain)
        self.centre = 0.5  # height at zero amplitude; techniques move it to their route
        self.delay_s = max(0.0, float(delay_s))
        self.reset()

    def reset(self) -> None:
        self._history: list[float] = []
        self._medians: list[tuple[float, float]] = []  # (aligned time, median)
        self._points: list[tuple] = []   # (aligned time, estimate, sample key)
        # the exact samples the last level() output interpolated between (software
        # latency, plan M5): ``left_key`` (the playout time is at or past its
        # sample), ``right_key`` and its weight 0..1; a hold has only ``left_key``.
        self.clear_shown()
        self._offset: float | None = None
        self._last_device_s: float | None = None
        self._shown: float | None = None

    def clear_shown(self) -> None:
        self.left_key, self.right_key, self.right_weight = None, None, 0.0

    def _aligned_time(self, host_s: float, device_ms) -> float:
        try:
            device_s = float(device_ms) / 1000.0
        except (TypeError, ValueError):
            return host_s
        if not math.isfinite(device_s):
            return host_s
        if self._last_device_s is not None and device_s <= self._last_device_s:
            self._offset = None  # device reset or reordering: re-anchor
        self._last_device_s = device_s
        offset = host_s - device_s
        if self._offset is None or offset < self._offset:
            self._offset = offset
        return device_s + self._offset

    def push(self, normalized_amp, host_s: float, device_ms=None, key=None) -> None:
        try:
            value = float(normalized_amp)
        except (TypeError, ValueError):
            return
        if not math.isfinite(value):
            return
        t = self._aligned_time(float(host_s), device_ms)
        if self._points and t <= self._points[-1][0]:
            t = self._points[-1][0] + 1e-3
        self._history.append(value)
        del self._history[:-self.median_samples]
        ordered = sorted(self._history)
        middle = len(ordered) // 2
        median = (ordered[middle] if len(ordered) % 2
                  else 0.5 * (ordered[middle - 1] + ordered[middle]))
        # The median is stamped at the newest sample, so on a steady breath the
        # estimate trails by (median_samples - 1) / 2 samples (0.1 s for 3).
        # Stamping it at the window centre removes that lag but roughly
        # doubles step-to-step jitter on quantized ADC data; smoothness wins.
        self._medians.append((t, median))
        self._medians = [(ti, vi) for ti, vi in self._medians
                         if t - ti <= self.fit_window_s + 1e-9]
        self._points.append((t, self._line_fit_end(t, median), key))
        del self._points[:-32]

    def _line_fit_end(self, t_end: float, fallback: float) -> float:
        """Least-squares line through the recent medians, evaluated at t_end."""
        if len(self._medians) < 3:
            return fallback
        n = len(self._medians)
        mean_t = sum(ti for ti, _ in self._medians) / n
        mean_v = sum(vi for _, vi in self._medians) / n
        var_t = sum((ti - mean_t) ** 2 for ti, _ in self._medians)
        if var_t <= 1e-12:
            return fallback
        slope = sum((ti - mean_t) * (vi - mean_v) for ti, vi in self._medians) / var_t
        return mean_v + slope * (t_end - mean_t)

    def _fraction(self, value: float) -> float:
        return max(0.0, min(1.0, self._uncompressed(value)))

    def _uncompressed(self, value: float) -> float:
        return self.centre + self.gain * value

    def level(self, now_s: float) -> float | None:
        """Median exhale-positive amplitude shown at ``now_s`` (playout-delayed)."""
        if not self._points:
            return None
        render_t = now_s - self.delay_s
        points = self._points
        if render_t < points[0][0]:
            # before the first sample's time: its value is shown, the playout has not reached it
            self.left_key, self.right_key, self.right_weight = None, points[0][2], 1.0
            return points[0][1]
        if render_t >= points[-1][0]:
            self.left_key, self.right_key, self.right_weight = points[-1][2], None, 0.0
            return points[-1][1]  # late sample: hold, never guess
        for (t0, v0, k0), (t1, v1, k1) in zip(reversed(points[:-1]), reversed(points[1:])):
            if t0 <= render_t < t1:
                amount = (render_t - t0) / max(t1 - t0, 1e-6)
                self.left_key, self.right_key, self.right_weight = k0, k1, amount
                return v0 + (v1 - v0) * amount
        self.left_key, self.right_key, self.right_weight = points[-1][2], None, 0.0
        return points[-1][1]

    def target(self, now_s: float) -> float | None:
        """Normalized playfield height (0 top, 1 bottom) shown at ``now_s``."""
        value = self.level(now_s)
        return None if value is None else self._fraction(value)

    def step(self, dt: float, now_s: float) -> float | None:
        """Shown playfield height, uncompressed (the caller applies the cushion)."""
        value = self.level(now_s)
        target = None if value is None else self._uncompressed(value)
        if target is None:
            return self._shown
        if self._shown is None or self.smoothing_s <= 0:
            self._shown = target
        else:
            blend = 1.0 - math.exp(-max(0.0, min(dt, 0.1)) / self.smoothing_s)
            self._shown += (target - self._shown) * blend
        return self._shown
