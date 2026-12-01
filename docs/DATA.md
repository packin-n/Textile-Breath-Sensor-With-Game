# Data

> **The study recordings are not part of this public repository.** The studies were approved by the
> ITU Social and Human Sciences Ethics Committee (ITU-SM.INAREK-2026-17) and participants consented to
> the research, not to public release of their recordings. The description below documents the file
> format the game writes, so you can record and analyse your own sessions.


`data/raw/` holds the study recordings exactly as the game and capture tools
wrote them. The one exception is `study_feedback.csv`, where local PC folder
paths were shortened to relative ones. `data/raw/SHA256SUMS.txt` lists a
checksum for every file. To check that nothing changed (Git Bash, from the
`data/raw` folder):

```bash
sha256sum -c SHA256SUMS.txt
```

All participants are identified by anonymous codes only. No names, contact
details, audio or video are stored. The belt signal is a raw ADC count of
a textile stretch sensor, not a medical measurement.

```
data/raw/
├── study1_characterisation/        Study 1, 27 Sep – 2 Oct 2026, codes P01–P06
├── study2_training_modes/          Study 2, 12–13 Oct 2026, codes P002–P007
│   └── excluded_P001/              P001, superseded protocol (not analysed)
└── SHA256SUMS.txt
```

Not included: pilot and test sessions (`PILOT-B`, `TEST-ROUTE`, `PRECHECK`),
February 2026 prototype captures, demo logs and development tool logs.

## Study 2: training modes (`study2_training_modes/`)

One game session per participant: a `*_game_session.csv` and a
`*_game_session_summary.json`. P002 has two sessions; the first one failed
the Fit Check and was restarted.

| Code | Sessions | Patterns (all 3 modes) | Notes |
|---|---|---|---|
| P002 | 2 | Gentle, Abdominal, Deep, Retention, Rapid | route delay 0.6 s; first session: Fit Check failed, restarted |
| P003 | 1 | Abdominal, Retention | route delay 0.6 s; Gentle was never done in cue-only mode (one Gentle run lost signal), so Gentle is not analysed |
| P004 | 1 | Gentle, Abdominal, Retention | route delay 0.3 s (default from here on) |
| P005 | 1 | Gentle, Abdominal, Retention | no Fit Check pass: the detector ran with its default settings |
| P006 | 1 | Gentle, Abdominal, Retention | modes in blocks; frequent spikes late in the session (runs 7–8) |
| P007 | 1 | Gentle, Abdominal, Retention | Abdominal repeated after a Fit Check Redo; the first round is analysed |

Which runs enter the analysis is decided by fixed rules, listed in
[`results/README.md`](../results/README.md#methods). The resulting run list
is `results/study2/selection.csv`.

**P001 (`excluded_P001/`)** was recorded on 9–10 October with an earlier
protocol: biofeedback mode only, observation mode, an older log format and
no Fit Check pass. It cannot be compared across modes and is not analysed.
It is kept for completeness.

### Game session CSV (`*_game_session.csv`)

One row per belt sample (`row_type = sample`, 10 per second) or per event
(`row_type = event`), on one PC clock. The main columns:

| Column | Meaning |
|---|---|
| `row_type`, `event_name` | `sample` or `event`; the event type (see below) |
| `host_monotonic` | PC clock (s); use it to put samples and events on one time line |
| `utc` | wall-clock time |
| `device_ms`, `sample_id`, `epoch`, `sample_time_s`, `time_basis`, `gap_before` | board clock and sample counter; `epoch` increases when the board restarts; `gap_before` marks lost samples |
| `raw` | **the belt signal**: raw 10-bit ADC count (rises when breathing out with the study wiring) |
| `filtered`, `amp`, `firmware_phase` | the firmware's own smoothing and phase guess (diagnostic only) |
| `stable_phase` | the PC detector `pc-stable-v1`: `INHALE`, `EXHALE` or `NEUTRAL` |
| `stable_normalized_slope`, `stable_normalized_amp`, `stable_robust_span`, `stable_confidence` | the detector's internal signals (slope against the thresholds, amplitude in ranges, signal span in ADC counts) |
| `selected_source` | which phase the game used: `STABLE` (PC detector) or `RAW` |
| `run_id`, `run_state`, `cycle`, `target_time_s`, `target_phase` | the current Challenge run, cycle, time in the run, and the cued phase (`INHALE`, `HOLD`, `EXHALE`; `REST`/`FREE` in Fit Check) |
| `app_state`, `game_mode`, `calibration_stage`, `calibration_status` | where the program was (menu, Fit Check stage, Challenge, Zen) |
| `character_y`, `control_fraction_raw`, `character_velocity` | the character on screen (pixels; y grows downwards) |
| `serial_line` | the exact text line received from the board |
| `details_json` | event details as JSON |

Important events:

| Event | Meaning |
|---|---|
| `MODE_START` / `MODE_END` | a run starts / ends. `details_json` holds the `condition` (`biofeedback` = game + belt, `pacer`, `cue_only`), the pattern and its timing, and `route_display_delay_s` |
| `CHALLENGE_CUE_TRANSITION` | the cue changed phase (the timing reference) |
| `RUN_EVALUATION` / `RESULT_SUMMARY` | the evaluator's per-run result as shown to the participant |
| `RUN_CANCELLED`, `MODE_CANCEL` | a run stopped early |
| `FIT_CHECK_START`, `PASS`, `FAIL_REWEAR`, `FIT_CHECK_REDO` | Fit Check attempts and outcomes |
| `DETECTED_PHASE_TRANSITION`, `MOTION_DIRECTION_TRANSITION` | detector phase changes; character direction changes |
| `SERIAL_CONNECTED` / `SERIAL_DISCONNECTED`, `FRAME_STALL` | connection and display problems |

### Session summary (`*_game_session_summary.json`)

Written when the game quits. Main keys:
- `metadata`: participant code and control settings
- `calibration`: Fit Check result and the wearer's scaling
- `rhythm_runs`: every evaluated run's timing summary
- `cancellations`, `abnormalities`: what went wrong
- `samples`: sample and packet-loss counts
- `mode_durations_s`: time spent in each screen

## Study 1: belt and detector characterisation (`study1_characterisation/`)

These are pilot recordings with the frozen v1.0 / v1.1 software. They were used to fix the preload, to compare phase
detectors and to choose how the character follows the belt.

| Files | What they are |
|---|---|
| `P01_preload{10,15,20}_wear*_eval.csv` | P01, paced breathing at 10 / 15 / 20 % belt preload (the preload test) |
| `P01_wear01_init_*.csv` | P01, first wear and initialisation captures |
| `P03_wearA_validation.csv`, `P03_wearB_validation.csv` | P03, the same protocol with the belt worn twice (re-wear test) |
| `P05_preload20_wearA_inhalefirst_3s*_eval.csv` | P05, 3 s in / 3 s out paced capture (fast-breathing test) |
| `P02`–`P06 *_game_session.csv` / `.json` | game sessions (Zen and Challenge) in the game-session format above. P04 tried several character-control settings, one per session |
| `study_feedback.csv` | short questionnaire per session (clarity, controllability, perceived delay, 1–5 / 0–4 scales) and a non-identifying note |

Capture files (`*_eval.csv`, `*_validation.csv`, `*_init_*.csv`) have one row
per sample or cue: `host_monotonic_s`, `raw`, `device_ms`, `filtered`,
`amp`, `predicted_phase`, `serial_line`, and for cue rows the `cue_event`.
Validation files add the protocol columns (`protocol_phase`, `scored`,
`cycle_index`, ...).

Sessions left out of the Study 1 analysis:
- P04 `004846` and `005932`: the belt contact was open for 38–40 s
- P05 `013313`: stopped by the operator during the Fit Check

## Adding new recordings

New sessions are written to `logs/`, which git ignores. When a session
belongs to a study:
1. Copy its `.csv` and `_summary.json` into the study folder (or a new one,
   such as `study3_<name>/`).
2. Add their checksums to `SHA256SUMS.txt` (`sha256sum <file>` in Git Bash).
3. Add a row to the table above.

Never edit a raw file. If a session must be excluded, write the rule in the
analysis code and the reason here.
