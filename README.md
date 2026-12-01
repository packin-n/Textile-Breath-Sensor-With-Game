# Breath Journey — a knitted respiration belt that drives a breathing game in real time

Code, firmware and results for **“Knit, Breathe, Play: A Knitted Respiration Sensing Belt for Real-Time Biofeedback”**
(O. F. Erzurumluoglu, **Y. Qiu**, S. Skach, A. Tuncay Atalay, O. Atalay, G. Ince, L. Cappello — E-Textiles 2026),
a collaboration between Scuola Superiore Sant’Anna and Istanbul Technical University.

<p align="center">
  <img src="docs/media/belt_controls_game.gif" height="340" alt="Stretching the knitted sensor moves the character in the game">
  <img src="docs/media/belt_hardware.jpg" height="340" alt="Knit structure, finished belt, and the sensor wired to a NodeMCU ESP8266">
</p>
<p align="center"><sub>Left: stretching the knitted sensor moves the in-game character (early prototype, 1.6× speed).
Right: merino wool + conductive yarn knit, the finished belt, and the voltage divider read by a NodeMCU ESP8266.</sub></p>

A machine-knitted strain sensor in an abdominal belt changes resistance as you breathe. A NodeMCU ESP8266 streams
the signal at 10 Hz; Python filters it, detects inhale / hold / exhale in real time, and drives **Breath Journey**,
a Pygame game whose character rides along a route shaped like the target breathing pattern (e.g. 4 s in, 2 s hold, 6 s out).

![Game screens: (a) Fit Check, (b) game + belt, the character follows the breath, (c) pacer, the character follows the cue, (d) cue only](results/study2/fig_game_v2.png)

## Results (as reported in the paper)

**Study 1 — technical validation (5 participants).** Against the belt’s own turning points, the real-time detector
agreed on 80 % of inhalation and 88 % of exhalation samples; detected rate 5.99 breaths/min for a 6.0 target;
the detector follows a breath change by about 1 s (18–20 % of a phase).

**Study 2 — user study (12 participants; the 6 in the belt group practised each technique in three modes).**

| Belt group, target transitions | Feedback game (belt) | Guide game | Timer |
|---|---|---|---|
| On time | **73 %** | 56 % | 63 % |
| Missed | **2 %** | 19 % | 21 % |

Median System Usability Scale score for the belt and game: 77.5. Figures and written summaries are in [`results/`](results/README.md).

**My part:** signal processing and the real-time phase detector, system design (firmware ↔ PC), the game, and running
and analysing the user studies.

## Quick start

Windows, Python 3.12, run from this folder:

```powershell
py -3.12 -m venv .venv-local
.\.venv-local\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

Play without a belt. The keyboard moves the character: `Space` breathe in,
`LeftShift` hold, no key breathe out.

```powershell
python main.py --keyboard-input
```

Play with the belt. Plug in the NodeMCU, close the Arduino Serial Monitor,
and use the CH340 COM port:

```powershell
python main.py --port COM4
```

In the menu: `I` Fit Check (do this first with a belt), `1` Challenge (choose
a pattern, then `Enter`), `2` Zen (free breathing), `Q` quit. Every session
writes a log to `logs/` (not uploaded; see [`docs/DATA.md`](docs/DATA.md)).

## Folder map

| Folder | Content |
|---|---|
| `main.py`, `core/`, `ui/` | the game: serial input, rhythm evaluator, screens |
| `tools/` | the game's support modules: the frozen `pc-stable-v1` detector (`adaptive_phase.py`), Fit Check, session logging, the live plot (`live_monitor.py`) |
| `Arduino/` | the NodeMCU ESP8266 firmware used in both studies (raw ADC at 10 Hz, 9600 baud) |
| `results/` | figures and written summaries of both studies |
| `docs/` | running a session; the recorded data |

Only files that the game or the live plot actually use are in this
repository. The study recordings and the analysis scripts are not public
(see [`docs/DATA.md`](docs/DATA.md)); `results/` keeps the figures and written summaries.

## Notes

- **Anonymous codes only.** Never put a name, email or other identifying text
  into `--participant-id`, `--session-note` or any file.
- **The detector is frozen.** `tools/adaptive_phase.py` (`pc-stable-v1`) and
  the firmware were fixed before data collection. Changing them would make
  new recordings incomparable with the published ones. Try alternatives
  offline on recorded data instead.
- **New sessions** are written to `logs/`, which git ignores.
- The belt amplitude is an interaction signal, not a lung-volume
  measurement. All timing results are relative to the cue; no airflow or
  spirometry reference was recorded.
