# Running a session

How to set up the belt and record one participant, the way Study 2 was run
(12–13 October 2026). Every command-line option is listed by
`python main.py --help`.

## 1. Hardware

| Part | Used in both studies |
|---|---|
| Sensor | knitted textile stretch belt, worn around the abdomen over light clothing |
| Board | NodeMCU ESP8266 clone with CH340 USB serial |
| Wiring | `3V3 → 1 kΩ → A0 → belt → GND` (with this wiring the raw value rises when breathing out) |
| Firmware | [`Arduino/nodemcu_esp8266/breath_game_esp8266/`](../Arduino/nodemcu_esp8266/breath_game_esp8266) (raw ADC, 10 Hz, 9600 baud, 15 s start-up) |

Use only the `3V3`, `GND` and `A0` pins, and never put 5 V on an ESP8266
input. The board is normally already flashed, so plugging it in is enough.
To flash a new board, use the Arduino IDE or `arduino-cli` with the ESP8266
core (version 3.1.2 was used; board `NodeMCU 1.0`, FQBN
`esp8266:esp8266:nodemcuv2`):

```powershell
arduino-cli compile --fqbn esp8266:esp8266:nodemcuv2 Arduino\nodemcu_esp8266\breath_game_esp8266
arduino-cli upload --fqbn esp8266:esp8266:nodemcuv2 -p COM4 Arduino\nodemcu_esp8266\breath_game_esp8266
```

The firmware prints `ms=...,raw=...,filtered=...,amp=...,phase=...` at
9600 baud. The game uses `raw`; the other fields are the firmware's own
diagnostics.

## 2. Before the participant arrives

1. Install the software once (see the [Quick start](../README.md#quick-start)).
2. Plug in the board and close the Arduino Serial Monitor: only one program
   can open the COM port.
3. Find the port (the CH340 one, e.g. `COM4`):

   ```powershell
   .\.venv-local\Scripts\python.exe -c "import serial.tools.list_ports as l; print([p.device + ' ' + p.description for p in l.comports()])"
   ```

4. Choose the next free anonymous code (`P008`, `P009`, ...) and the mode
   order for this participant (see section 4).

## 3. Start the game and the live plot

Terminal 1, the game. Use the anonymous code only:

```powershell
.\.venv-local\Scripts\python.exe main.py --port COM4 --participant-id P008 --telemetry-port 47800
```

Terminal 2, the live plot for the researcher (raw signal, slope with the
detector thresholds, detected phase, character vs route):

```powershell
.\.venv-local\Scripts\python.exe tools\live_monitor.py --port 47800 --panels raw slope phase game
```

The route is drawn 0.3 s after cue time by default (`--route-delay`). P002
and P003 were recorded with 0.6 s. The value is logged with every run.

## 4. The session (about 15–30 minutes)

1. **Fit the belt** around the abdomen, snug but comfortable. The participant
   sits facing the laptop.
2. **Fit Check** (`I`, about 40 s): rest, follow two tone-guided breaths, then
   breathe freely until it shows PASS. It checks connection, range,
   saturation, artefacts and polarity, and sets the wearer's scaling. If it
   fails, the belt moves or the connection drops, click **Redo** (top right)
   or press `R`. After a pass, `Enter` returns to the menu.
3. **Practice:** one short Challenge run in game + belt mode, not analysed.
4. **Main runs:** for each pattern, run all three modes before moving to
   the next pattern. Press `1`, choose the pattern, then `Enter` to open its
   settings. Set **Condition**, then `Enter` to start.

   | Pattern | Timing | Cycles |
   |---|---|---|
   | Gentle | 3 s in / 3 s out | 10 |
   | Abdominal | 4 s in / 2 s hold / 6 s out | 5 |
   | Retention | 4 s in / 4 s hold / 6 s out | 5 |

   | Condition (setting) | Called in the paper | What the participant sees |
   |---|---|---|
   | `biofeedback` | Game + belt | the character follows their breath |
   | `pacer` | Game (pacer) | the same game, but the character follows the cue |
   | `cue_only` | Cue only | no game: a circle grows and shrinks with the cue, with a countdown |

   Change the mode order between participants (and between patterns), so
   that no mode is always first or last. Write down the order you used.
5. **Short break** of 1–2 minutes between runs. After any belt adjustment,
   do Fit Check **Redo** before the next run.
6. **If a run loses signal**, the game pauses. It can be repeated; the
   analysis keeps only the first run that reaches at least 90 % valid
   signal.
7. **Questionnaire (optional):** with a Google Forms link in
   `questionnaire_url.txt`, `Q` on the results screen opens it for that run.
8. **Finish:** go back to the menu and press `Q` to quit, so the summary
   file is written.

## 5. During the session, watch

- The live plot's raw signal should move clearly with each breath. A flat
  line or a sudden jump means the belt slipped or a contact opened: pause,
  refit, and do Fit Check Redo.
- Long sessions: in both studies, short spikes became frequent only after
  about 12 minutes of wear. Watch for them in later runs.
- The bottom bars of the game screen are researcher diagnostics. The
  participant can ignore them.

## 6. After the session

The game wrote two files to `logs/`:

- `P008_<date>_<time>_game_session.csv`: every sample and event
- `P008_<date>_<time>_game_session_summary.json`: metadata and per-run results

The results screen after each run already shows that run's timing. The
summary file holds the same numbers for every run (`rhythm_runs`).

`logs/` is ignored by git. To add the session to a shared dataset, copy
both files into a study folder under `data/raw/`, add their checksums to
`data/raw/SHA256SUMS.txt`, and note the session in [`DATA.md`](DATA.md).
