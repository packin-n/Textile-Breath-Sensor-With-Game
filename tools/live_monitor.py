"""Live observation windows for a running breath game.

Start the game with ``--telemetry-port 47800`` and run, in another terminal:

    .venv-local\\Scripts\\python.exe tools\\live_monitor.py                 # one window
    .venv-local\\Scripts\\python.exe tools\\live_monitor.py --layout separate

Panels (choose with ``--panels``):

* ``raw``   raw ADC and firmware-filtered signal, shaded by the cued phase
* ``slope`` frozen pc-stable-v1 normalized slope, enter lines and neutral band
* ``phase`` Stable phase (drives the default control) and cue; the firmware's
  own phase is hidden unless ``--show-firmware`` (it flips every few samples)
* ``game``  Challenge route vs character height (up = inhale)

The monitor only reads what the game already logs; it cannot change the
game, the detector or the recording.  ``--snapshot out.png --duration 60``
records headlessly and saves the figure(s) instead of opening windows.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.adaptive_phase import AdaptiveConfig  # noqa: E402
from tools.telemetry import DEFAULT_PORT, HOST  # noqa: E402

PANELS = ("raw", "slope", "phase", "game")
PHASE_VALUE = {"IN": 1.0, "INHALE": 1.0, "EX": -1.0, "EXHALE": -1.0,
               "HOLD": 0.0, "NEUTRAL": 0.0}
CUE_COLORS = {1.0: "#dbe9fb", -1.0: "#fbe7d6"}  # inhale blue, exhale orange


def _float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def _phase(value):
    return PHASE_VALUE.get(str(value or "").strip().upper(), math.nan)


class Buffer:
    """Rolling store of the latest ``window_s`` seconds of telemetry."""

    FIELDS = ("t", "raw", "filtered", "slope", "stable", "firmware", "cue",
              "character", "route")

    def __init__(self, window_s: float):
        self.window_s = window_s
        self.data = {name: collections.deque() for name in self.FIELDS}
        self.latest = {}
        self.received = 0
        self.first_arrival = None

    def add(self, sample: dict) -> None:
        t = _float(sample.get("host_s"))
        if not math.isfinite(t):
            t = time.monotonic()
        if self.data["t"] and t < self.data["t"][-1] - 5.0:
            for series in self.data.values():  # game restarted: new timeline
                series.clear()
        character = _float(sample.get("character_frac"))
        route = _float(sample.get("route_frac"))
        values = {
            "t": t,
            "raw": _float(sample.get("raw")),
            "filtered": _float(sample.get("filtered")),
            "slope": _float(sample.get("stable_normalized_slope")),
            "stable": _phase(sample.get("stable_phase")),
            "firmware": _phase(sample.get("firmware_phase")),
            "cue": _phase(sample.get("target_phase")),
            "character": 1.0 - character if math.isfinite(character) else math.nan,
            "route": 1.0 - route if math.isfinite(route) else math.nan,
        }
        for name, value in values.items():
            self.data[name].append(value)
        while self.data["t"] and t - self.data["t"][0] > self.window_s:
            for series in self.data.values():
                series.popleft()
        self.latest = sample
        self.received += 1
        if self.first_arrival is None:
            self.first_arrival = time.monotonic()

    def relative(self, name):
        if not self.data["t"]:
            return [], []
        now = self.data["t"][-1]
        return [t - now for t in self.data["t"]], list(self.data[name])

    def rate_hz(self):
        t = self.data["t"]
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 2 and t[-1] > t[0] else math.nan


class Receiver:
    def __init__(self, port: int):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind((HOST, port))
        self.socket.setblocking(False)

    def drain(self, buffer: Buffer) -> int:
        count = 0
        while True:
            try:
                payload, _ = self.socket.recvfrom(65536)
            except (BlockingIOError, OSError):
                return count
            try:
                buffer.add(json.loads(payload.decode("utf-8")))
                count += 1
            except (ValueError, UnicodeDecodeError):
                continue


class PanelSet:
    """Create and refresh the chosen panels on matplotlib axes."""

    def __init__(self, axes_by_panel, window_s, show_firmware=False):
        self.axes = axes_by_panel
        self.window_s = window_s
        self.lines = {}
        self.shading = []
        config = AdaptiveConfig()
        for panel, ax in axes_by_panel.items():
            ax.set_xlim(-window_s, 0)
            ax.grid(alpha=0.3)
            if panel == "raw":
                self.lines["raw"], = ax.plot([], [], color="#6e7781", lw=0.9, label="raw ADC")
                self.lines["filtered"], = ax.plot([], [], color="#0969da", lw=1.6,
                                                  label="firmware filtered")
                ax.set_ylabel("ADC counts")
                ax.set_title("Raw ADC  (shading: cue blue = inhale, orange = exhale)",
                             fontsize=9, loc="left")
            elif panel == "slope":
                self.lines["slope"], = ax.plot([], [], color="#bf3989", lw=1.3,
                                               label=f"{config.slope_window_s:.1f} s regression slope")
                # The keep threshold (exit_slope_per_s) is not drawn: the
                # neutral band is checked first and is wider, so in the frozen
                # detector it never decides a phase.
                for sign in (1, -1):
                    ax.axhline(sign * config.enter_slope_per_s, color="#24292f", ls="--", lw=0.8)
                ax.axhspan(-config.hold_slope_per_s, config.hold_slope_per_s,
                           color="#afb8c1", alpha=0.35)
                ax.axhline(0, color="#57606a", lw=0.6)
                ax.set_ylim(-1.0, 1.0)
                ax.set_ylabel("spans / s")
                ax.set_title(f"Normalized slope (+ = exhale)   -- beyond ±{config.enter_slope_per_s}: "
                             f"switch phase   grey ±{config.hold_slope_per_s}: neutral if held "
                             f"{config.hold_confirm_s:.1f} s", fontsize=9, loc="left")
            elif panel == "phase":
                self.lines["cue"], = ax.step([], [], where="post", color="#54aeff", lw=4,
                                             alpha=0.45, label="cue")
                if show_firmware:
                    self.lines["firmware"], = ax.step([], [], where="post", color="#8c959f",
                                                      lw=0.9, label="firmware (on-board)")
                self.lines["stable"], = ax.step([], [], where="post", color="#1a7f37",
                                                lw=2.0, label="Stable (pc-stable-v1)")
                ax.set_ylim(-1.4, 1.4)
                ax.set_yticks([-1, 0, 1], ["EX", "neutral", "IN"])
                ax.set_title("Breath phase", fontsize=9, loc="left")
            elif panel == "game":
                self.lines["route"], = ax.plot([], [], color="#bc4c00", lw=3, alpha=0.5,
                                               label="route centre")
                self.lines["character"], = ax.plot([], [], color="#0969da", lw=1.6,
                                                   label="character")
                ax.set_ylim(0, 1)
                ax.set_ylabel("height (up = inhale)")
                ax.set_title("Challenge: route vs character", fontsize=9, loc="left")
            ax.legend(loc="upper left", fontsize=7)
        list(axes_by_panel.values())[-1].set_xlabel("seconds before now")

    def refresh(self, buffer: Buffer) -> None:
        for name, line in self.lines.items():
            x, y = buffer.relative(name)
            line.set_data(x, y)
        raw_ax = self.axes.get("raw")
        if raw_ax is not None:
            for patch in self.shading:
                patch.remove()
            self.shading = []
            x, cue = buffer.relative("cue")
            start = 0
            for index in range(1, len(x) + 1):
                if index == len(x) or cue[index] != cue[start]:
                    color = CUE_COLORS.get(cue[start])
                    if color and index - 1 > start:
                        self.shading.append(raw_ax.axvspan(x[start], x[index - 1],
                                                           color=color, zorder=0))
                    start = index
            values = [v for v in list(buffer.data["raw"]) + list(buffer.data["filtered"])
                      if math.isfinite(v)]
            if values:
                low, high = min(values), max(values)
                pad = max(2.0, 0.08 * (high - low))
                raw_ax.set_ylim(low - pad, high + pad)


def build_figures(panels, layout, window_s, plt, show_firmware=False):
    figures, panel_sets = [], []
    if layout == "combined":
        fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.3 * len(panels) + 0.6),
                                 sharex=True, squeeze=False)
        fig.canvas.manager.set_window_title("Breath monitor")
        figures.append(fig)
        panel_sets.append(PanelSet(dict(zip(panels, axes[:, 0])), window_s, show_firmware))
    else:
        for panel in panels:
            fig, ax = plt.subplots(figsize=(9, 3.0))
            fig.canvas.manager.set_window_title(f"Breath monitor - {panel}")
            figures.append(fig)
            panel_sets.append(PanelSet({panel: ax}, window_s, show_firmware))
    for fig in figures:
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    return figures, panel_sets


def status_text(buffer: Buffer, port: int) -> str:
    if not buffer.received:
        return f"Waiting for the game on UDP {port} (start main.py with --telemetry-port {port})"
    latest = buffer.latest
    return (f"{latest.get('app_state', '')}  |  control {latest.get('control_mode', '')}  |  "
            f"{buffer.rate_hz():.1f} Hz  |  Stable {latest.get('stable_phase', '')}  |  "
            f"cue {latest.get('target_phase', '') or '-'}  |  samples {buffer.received}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=["raw", "slope", "phase"])
    parser.add_argument("--layout", choices=("combined", "separate"), default="combined")
    parser.add_argument("--window", type=float, default=30.0, help="seconds shown")
    parser.add_argument("--show-firmware", action="store_true",
                        help="also draw the ESP8266's own phase in the phase panel")
    parser.add_argument("--snapshot", type=Path,
                        help="record headlessly and save PNG(s) here instead of opening windows")
    parser.add_argument("--duration", type=float, default=60.0,
                        help="seconds to record for --snapshot")
    args = parser.parse_args()

    import matplotlib
    if args.snapshot:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buffer = Buffer(args.window)
    receiver = Receiver(args.port)
    figures, panel_sets = build_figures(args.panels, args.layout, args.window, plt,
                                        args.show_firmware)

    def update():
        receiver.drain(buffer)
        text = status_text(buffer, args.port)
        for fig, panels in zip(figures, panel_sets):
            panels.refresh(buffer)
            fig.suptitle(text, fontsize=9)
            fig.canvas.draw_idle()

    if args.snapshot:
        end = time.monotonic() + args.duration
        while time.monotonic() < end:
            receiver.drain(buffer)
            time.sleep(0.05)
        update()
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        for fig, panel in zip(figures, args.panels if args.layout == "separate" else ["all"]):
            path = (args.snapshot if args.layout == "combined"
                    else args.snapshot.with_name(f"{args.snapshot.stem}_{panel}{args.snapshot.suffix}"))
            fig.savefig(path, dpi=130)
            print(f"[live-monitor] saved {path} ({buffer.received} samples)")
        return

    timer = figures[0].canvas.new_timer(interval=100)
    timer.add_callback(update)
    timer.start()
    update()
    plt.show()


if __name__ == "__main__":
    main()
