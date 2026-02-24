import argparse
import collections
import re
import time

try:
    import serial
except Exception:
    serial = None

try:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
except Exception:
    plt = None
    FuncAnimation = None


DATA_RE = re.compile(
    r"^DATA,(?P<t_ms>\d+),(?P<adc>[-+]?\d*\.?\d+),(?P<vout>[-+]?\d*\.?\d+),"
    r"(?P<rs>[-+]?\d*\.?\d+),(?P<rfilt>[-+]?\d*\.?\d+),(?P<amp>[-+]?\d*\.?\d+),"
    r"(?P<slope>[-+]?\d*\.?\d+),(?P<phase>[A-Z]+),(?P<rmin>[-+]?\d*\.?\d+),"
    r"(?P<rmax>[-+]?\d*\.?\d+)$"
)

RS_PATTERNS = [
    re.compile(r"(?:rsensor|direnc|resistance)\s*[:=]\s*(?P<rs>[-+]?\d*\.?\d+)", re.I),
    re.compile(r"rs\s*[:=]\s*(?P<rs>[-+]?\d*\.?\d+)", re.I),
    re.compile(r"^\s*(?P<rs>[-+]?\d*\.?\d+)\s*$", re.I),
]

RS_PHASE_PATTERNS = [
    re.compile(r"rs\s*=\s*(?P<rs>[-+]?\d*\.?\d+)\s*,\s*phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)", re.I),
    re.compile(r"(?:rsensor|resistance)\s*[:=]\s*(?P<rs>[-+]?\d*\.?\d+)\s*,\s*phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)", re.I),
]


def try_parse_rs(line: str):
    line = line.strip()
    for pat in RS_PATTERNS:
        m = pat.search(line)
        if m:
            return float(m.group("rs"))
    return None


def try_parse_rs_phase(line: str):
    line = line.strip()
    for pat in RS_PHASE_PATTERNS:
        m = pat.search(line)
        if m:
            return float(m.group("rs")), m.group("phase").strip().upper()
    return None, None


class RsNormalizer:
    def __init__(self, alpha=0.22, min_span=6.0, drift=0.001):
        self.alpha = alpha
        self.min_span = min_span
        self.drift = drift
        self.rfilt = None
        self.rmin = None
        self.rmax = None
        self.prev_amp = None

    def update(self, rs: float, phase_hint=None):
        if self.rfilt is None:
            self.rfilt = rs
        self.rfilt = (1.0 - self.alpha) * self.rfilt + self.alpha * rs

        if self.rmin is None or self.rmax is None:
            self.rmin = self.rfilt
            self.rmax = self.rfilt
        else:
            if self.rfilt < self.rmin:
                self.rmin = self.rfilt
            else:
                self.rmin += self.drift * (self.rfilt - self.rmin)
            if self.rfilt > self.rmax:
                self.rmax = self.rfilt
            else:
                self.rmax += self.drift * (self.rfilt - self.rmax)

        span = max(self.min_span, self.rmax - self.rmin)
        amp = max(0.0, min(1.0, (self.rfilt - self.rmin) / span))
        prev = amp if self.prev_amp is None else self.prev_amp
        slope = amp - prev
        self.prev_amp = amp
        if phase_hint in ("IN", "INHALE", "I", "1", "UP"):
            phase = "IN"
        elif phase_hint in ("EX", "EXHALE", "E", "0", "DOWN"):
            phase = "EX"
        elif phase_hint in ("HOLD", "H", "2", "MID", "PAUSE"):
            phase = "HOLD"
        else:
            if slope > 0.004:
                phase = "IN"
            elif slope < -0.004:
                phase = "EX"
            else:
                phase = "HOLD"
        return self.rfilt, amp, slope, phase


def main():
    ap = argparse.ArgumentParser(description="Live plot BreathRing serial stream")
    ap.add_argument("--port", required=True, help="COM port, e.g. COM6")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--window", type=float, default=30.0, help="seconds shown in chart")
    args = ap.parse_args()

    if serial is None:
        raise RuntimeError("pyserial not installed. Run: pip install pyserial")
    if plt is None or FuncAnimation is None:
        raise RuntimeError("matplotlib not installed. Run: pip install matplotlib")

    ser = serial.Serial(args.port, args.baud, timeout=0.05)
    t0 = time.time()
    window_s = max(5.0, args.window)
    norm = RsNormalizer()

    t_buf = collections.deque()
    rs_buf = collections.deque()
    rf_buf = collections.deque()
    v_buf = collections.deque()
    amp_buf = collections.deque()
    slope_buf = collections.deque()
    phase_buf = collections.deque()

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle(f"BreathRing Live View - {args.port} @ {args.baud}")
    ax_r, ax_a = axes

    ln_rs, = ax_r.plot([], [], label="rs(ohm)", color="#ff8c42")
    ln_rf, = ax_r.plot([], [], label="rfilt(ohm)", color="#3f88c5")
    ax_r.set_ylabel("Ohm")
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(loc="upper left")

    ln_amp, = ax_a.plot([], [], label="amp(0-1)", color="#8e44ad")
    ln_slope, = ax_a.plot([], [], label="slope*20", color="#d62828")
    ax_a.set_ylabel("Norm")
    ax_a.set_xlabel("Time (s)")
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="upper left")

    last_print = time.time()

    def update(_frame):
        nonlocal last_print
        for _ in range(240):
            line = ser.readline().decode(errors="ignore").strip()
            if not line:
                break

            m = DATA_RE.match(line)
            if m:
                d = m.groupdict()
                t = float(d["t_ms"]) / 1000.0
                rs = float(d["rs"])
                rf = float(d["rfilt"])
                v = float(d["vout"])
                amp = float(d["amp"])
                slope = float(d["slope"])
                phase = d["phase"]
            else:
                rs, phase_hint = try_parse_rs_phase(line)
                if rs is None:
                    rs = try_parse_rs(line)
                if rs is None:
                    continue
                t = time.time() - t0
                rf, amp, slope, phase = norm.update(rs, phase_hint)
                v = float("nan")

            t_buf.append(t)
            rs_buf.append(rs)
            rf_buf.append(rf)
            v_buf.append(v)
            amp_buf.append(amp)
            slope_buf.append(slope)
            phase_buf.append(phase)

        if not t_buf:
            return ln_rs, ln_rf, ln_amp, ln_slope

        t_now = t_buf[-1]
        t_min = t_now - window_s
        while t_buf and t_buf[0] < t_min:
            t_buf.popleft()
            rs_buf.popleft()
            rf_buf.popleft()
            v_buf.popleft()
            amp_buf.popleft()
            slope_buf.popleft()
            phase_buf.popleft()

        x = list(t_buf)
        rs = list(rs_buf)
        rf = list(rf_buf)
        v = list(v_buf)
        amp = list(amp_buf)
        slope_scaled = [s * 20.0 for s in slope_buf]

        ln_rs.set_data(x, rs)
        ln_rf.set_data(x, rf)
        ln_amp.set_data(x, amp)
        ln_slope.set_data(x, slope_scaled)

        ax_r.set_xlim(max(0, t_min), t_now)
        ax_r.set_ylim(min(min(rs), min(rf)) - 2, max(max(rs), max(rf)) + 2)

        ax_a.set_xlim(max(0, t_min), t_now)
        ax_a.set_ylim(min(min(amp), min(slope_scaled)) - 0.05, max(max(amp), max(slope_scaled)) + 0.05)

        if time.time() - last_print > 1.0:
            phase = phase_buf[-1] if phase_buf else "NA"
            print(f"phase={phase}  rs={rs[-1]:.2f}ohm  rfilt={rf[-1]:.2f}ohm  amp={amp[-1]:.3f}")
            last_print = time.time()

        return ln_rs, ln_rf, ln_amp, ln_slope

    _ani = FuncAnimation(fig, update, interval=60, blit=False, cache_frame_data=False)
    try:
        plt.tight_layout()
        plt.show()
    finally:
        ser.close()


if __name__ == "__main__":
    main()
