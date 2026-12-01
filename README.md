# BreathRing — Knitted Respiration Belt + Breath-Controlled Game

Code for the sensing and game side of **“Knit, Breathe, Play: A Knitted Respiration Sensing Belt for Real-Time Biofeedback”**
(O. F. Erzurumluoglu, **Y. Qiu**, S. Skach, A. Tuncay Atalay, O. Atalay, G. Ince, L. Cappello — E-Textiles 2026),
a collaboration between Scuola Superiore Sant’Anna and Istanbul Technical University.

A machine-knitted strain sensor in a belt measures abdominal expansion; a microcontroller streams the signal at ~10 Hz;
Python filters and normalizes it, detects inhale / hold / exhale, and drives a side-scrolling Pygame game in real time.

> 📷 *Add a GIF of the game running with the belt here — it is the first thing visitors look at.*

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Run with keyboard input:

```powershell
python main.py
```

Run with Arduino serial input:

```powershell
python main.py --port COM6 --baud 115200
```

## Game Modes and Controls

- Menu
  - `1`: Challenge mode
  - `2`: Zen mode
  - `Q` / `Esc`: quit
- In game
  - `Space` / `W` / `Up`: inhale (rise)
  - `LeftShift` / `S`: hold
  - no key: exhale (descend)
  - `Esc`: back to menu

## Hardware and Firmware

- Board: Arduino UNO/Nano (or compatible)
- Baud: `115200`
- Default sample period in recommended firmware: `100 ms` (~10 Hz)
- Verified resistor baseline: `R_fixed = 470 + 470 = 940 ohm`

Recommended upload target:

- `Arduino/output_to_game/output_to_game.ino`

Default wiring in that sketch (`DIVIDER_MODE = 0`):

- `5V -> R_sensor (belt) -> A0 -> R_fixed -> GND`
- `R_sensor = R_fixed * (V_in / V_out - 1)`

Alternative simple sketch:

- `Arduino/simple_signal/simple_signal.ino` (prints resistance only)

## Serial Input Format

`main.py` accepts newline-based packets including:

- `breath=0.63,phase=1`
- `amp=0.63,phase=IN`
- `0.63,1`
- `rs=123.4,phase=EX`
- `Rsensor: 123.4`
- `123.4`

Phase tokens:

- inhale: `1`, `IN`, `INHALE`, `I`, `UP`
- hold: `2`, `HOLD`, `H`, `MID`, `PAUSE`
- exhale: `0`, `EX`, `EXHALE`, `E`, `DOWN`

If phase is missing, the game infers it from signal slope.

## Tools

Live plot:

```powershell
python tools/breath_live_plot.py --port COM6 --baud 115200 --window 30
```

Capture CSV:

```powershell
python tools/breath_capture.py --port COM6 --baud 115200 --seconds 180 --wait
```

Capture CSV to custom path:

```powershell
python tools/breath_capture.py --port COM6 --baud 115200 --seconds 180 --out logs\session1.csv --wait
```

Analyze captured CSV:

```powershell
python tools/breath_analyze.py --in logs\breath_capture_YYYYMMDD_HHMMSS.csv
```

## Recommended Workflow

1. Upload `Arduino/output_to_game/output_to_game.ino`.
2. Validate live signal with `breath_live_plot.py`.
3. Record 2-5 minutes with `breath_capture.py`.
4. Run `breath_analyze.py` and tune firmware parameters.
5. Re-test in `main.py` challenge and zen modes.

## COM Port Rule

One COM port can only be used by one process at a time.

Do not run these simultaneously on the same port:

- Arduino Serial Monitor/Plotter
- `python main.py --port ...`
- `python tools/breath_live_plot.py --port ...`
- `python tools/breath_capture.py --port ...`

If you get `PermissionError(13)` or `Access is denied`:

1. Close Serial Monitor/Plotter.
2. Stop other Python programs using the same COM port.
3. Re-plug USB and verify the COM number.
4. Retry (or use `--wait` in capture tool).

## Project Structure

- `main.py`: game runtime
- `requirements.txt`: Python dependencies
- `Arduino/output_to_game/output_to_game.ino`: recommended firmware
- `Arduino/simple_signal/simple_signal.ino`: minimal resistance output sketch
- `tools/breath_live_plot.py`: live serial chart
- `tools/breath_capture.py`: capture serial to CSV
- `tools/breath_analyze.py`: analyze captured CSV

