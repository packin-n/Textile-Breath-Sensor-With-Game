import argparse
import csv
import datetime as dt
import os
import re
import sys
import time

try:
    import serial
    from serial.tools import list_ports
except Exception:
    serial = None
    list_ports = None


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


def ensure_dir(path: str):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def default_outfile():
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join("logs", f"breath_capture_{ts}.csv")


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
        return self.rfilt, amp, slope, phase, self.rmin, self.rmax


def open_serial_with_retry(port: str, baud: int, wait: bool):
    while True:
        try:
            return serial.Serial(port, baud, timeout=0.2)
        except Exception as e:
            print(f"[capture] failed to open {port}: {e}", file=sys.stderr)
            if list_ports is not None:
                ports = list(list_ports.comports())
                if ports:
                    print("[capture] available ports:", file=sys.stderr)
                    for p in ports:
                        print(f"  - {p.device}: {p.description}", file=sys.stderr)
            print("[capture] close Serial Monitor/Plotter and other port users.", file=sys.stderr)
            if not wait:
                sys.exit(3)
            time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser(description="Capture BreathRing serial stream to CSV")
    ap.add_argument("--port", required=True, help="COM port, e.g. COM6")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--seconds", type=int, default=120, help="Capture duration")
    ap.add_argument("--out", default=None, help="Output CSV path")
    ap.add_argument("--wait", action="store_true", help="Retry if port is busy")
    args = ap.parse_args()

    if serial is None:
        raise RuntimeError("pyserial not installed. Run: pip install pyserial")

    out_path = args.out or default_outfile()
    ensure_dir(out_path)

    ser = open_serial_with_retry(args.port, args.baud, args.wait)
    t_start = time.time()
    t_end = t_start + args.seconds
    normalizer = RsNormalizer()

    rows = 0
    ignored = 0
    mode_data = 0
    mode_rs = 0

    fieldnames = [
        "host_ts",
        "t_ms",
        "adc",
        "vout",
        "rs",
        "rfilt",
        "amp",
        "slope",
        "phase",
        "rmin",
        "rmax",
    ]

    print(f"[capture] port={args.port} baud={args.baud} seconds={args.seconds}")
    print(f"[capture] output={out_path}")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        while time.time() < t_end:
            line = ser.readline().decode(errors="ignore").strip()
            if not line:
                continue

            host_ts = time.time()
            m = DATA_RE.match(line)
            if m:
                row = m.groupdict()
                row["host_ts"] = f"{host_ts:.3f}"
                writer.writerow(row)
                rows += 1
                mode_data += 1
                continue

            rs, phase_hint = try_parse_rs_phase(line)
            if rs is None:
                rs = try_parse_rs(line)
            if rs is None:
                ignored += 1
                continue

            rf, amp, slope, phase, rmin, rmax = normalizer.update(rs, phase_hint)
            row = {
                "host_ts": f"{host_ts:.3f}",
                "t_ms": f"{(host_ts - t_start) * 1000.0:.0f}",
                "adc": "nan",
                "vout": "nan",
                "rs": f"{rs:.4f}",
                "rfilt": f"{rf:.4f}",
                "amp": f"{amp:.4f}",
                "slope": f"{slope:.5f}",
                "phase": phase,
                "rmin": f"{rmin:.4f}",
                "rmax": f"{rmax:.4f}",
            }
            writer.writerow(row)
            rows += 1
            mode_rs += 1

    ser.close()
    print(f"[capture] rows={rows} ignored={ignored} data_rows={mode_data} rs_rows={mode_rs}")
    if rows == 0:
        print("[capture] no usable rows. Check firmware output and COM port.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
