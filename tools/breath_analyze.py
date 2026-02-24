import argparse
import csv
import math
import statistics
from typing import List, Tuple


def percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if q <= 0:
        return sorted_vals[0]
    if q >= 1:
        return sorted_vals[-1]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def read_csv(path: str):
    t = []
    rs = []
    rfilt = []
    amp = []
    slope = []
    phase = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t.append(float(row["t_ms"]) / 1000.0)
            rs.append(float(row["rs"]))
            rfilt.append(float(row["rfilt"]))
            amp.append(float(row["amp"]))
            slope.append(float(row["slope"]))
            phase.append(row["phase"])
    return t, rs, rfilt, amp, slope, phase


def estimate_fs(t: List[float]) -> float:
    if len(t) < 2:
        return float("nan")
    dt = [t[i] - t[i - 1] for i in range(1, len(t))]
    md = statistics.median(dt)
    if md <= 0:
        return float("nan")
    return 1.0 / md


def count_peaks(t: List[float], y: List[float], min_gap_s: float = 1.5, min_prom: float = 0.05) -> Tuple[int, List[int]]:
    # Simple local-maxima peak detector with gap+prominence constraints
    n = len(y)
    if n < 3:
        return 0, []

    peaks = []
    last_t = -1e9
    for i in range(1, n - 1):
        if not (y[i] > y[i - 1] and y[i] >= y[i + 1]):
            continue
        if t[i] - last_t < min_gap_s:
            continue
        left_min = min(y[max(0, i - 20):i]) if i > 0 else y[i]
        right_min = min(y[i + 1:min(n, i + 21)]) if i + 1 < n else y[i]
        prom = y[i] - max(left_min, right_min)
        if prom < min_prom:
            continue
        peaks.append(i)
        last_t = t[i]
    return len(peaks), peaks


def main():
    ap = argparse.ArgumentParser(description="Analyze BreathRing captured CSV")
    ap.add_argument("--in", dest="infile", required=True, help="Input CSV from breath_capture.py")
    args = ap.parse_args()

    t, rs, rfilt, amp, slope, phase = read_csv(args.infile)
    if len(t) < 20:
        raise RuntimeError("Too few rows for analysis.")

    fs = estimate_fs(t)
    dur = t[-1] - t[0]

    rs_sorted = sorted(rs)
    rf_sorted = sorted(rfilt)
    amp_sorted = sorted(amp)
    slope_abs = [abs(v) for v in slope]
    slope_sorted = sorted(slope_abs)

    p10 = percentile(rf_sorted, 0.10)
    p50 = percentile(rf_sorted, 0.50)
    p90 = percentile(rf_sorted, 0.90)

    amp_noise = percentile(slope_sorted, 0.70)  # robust "normal" slope band
    rec_phase_th = max(0.003, min(0.02, amp_noise * 1.8))

    pk_count, _ = count_peaks(t, amp, min_gap_s=1.5, min_prom=0.05)
    bpm = (pk_count / dur) * 60.0 if dur > 0 else float("nan")

    phase_counts = {
        "IN": sum(1 for p in phase if p == "IN"),
        "HOLD": sum(1 for p in phase if p == "HOLD"),
        "EX": sum(1 for p in phase if p == "EX"),
    }
    total = max(1, len(phase))

    print("=== Breath Data Analysis ===")
    print(f"rows: {len(t)}")
    print(f"duration_s: {dur:.2f}")
    print(f"sample_rate_hz (median): {fs:.2f}")
    print("")
    print("Resistance (ohm)")
    print(f"  rs min/median/max: {min(rs):.2f} / {statistics.median(rs):.2f} / {max(rs):.2f}")
    print(f"  rfilt p10/p50/p90: {p10:.2f} / {p50:.2f} / {p90:.2f}")
    print("")
    print("Amplitude (normalized)")
    print(f"  amp min/median/max: {min(amp):.3f} / {statistics.median(amp):.3f} / {max(amp):.3f}")
    print("")
    print("Breathing rhythm")
    print(f"  estimated peaks: {pk_count}")
    print(f"  estimated bpm: {bpm:.2f}")
    print("")
    print("Phase distribution")
    print(f"  IN:   {phase_counts['IN']} ({phase_counts['IN'] / total * 100:.1f}%)")
    print(f"  HOLD: {phase_counts['HOLD']} ({phase_counts['HOLD'] / total * 100:.1f}%)")
    print(f"  EX:   {phase_counts['EX']} ({phase_counts['EX'] / total * 100:.1f}%)")
    print("")
    print("Suggested parameter update")
    print(f"  PHASE_SLOPE_TH ~= {rec_phase_th:.4f}")
    print(f"  MIN_SPAN_OHM ~= {max(6.0, (p90 - p10) * 0.15):.2f}")
    print("  If HOLD too short, increase PHASE_SLOPE_TH.")
    print("  If response too slow, increase LP_ALPHA slightly.")


if __name__ == "__main__":
    main()

