# Results

Figures and written summaries of both studies, computed from the study
recordings (the methods are at the end of this page). The only exception
is `study2/fig_game_v2`, which is made of screen captures of the game. The
raw recordings and the analysis code are not public (see
[`../docs/DATA.md`](../docs/DATA.md)). These summaries were written during the
analysis; where a number differs slightly from the paper, the paper is final.

There is no airflow or spirometry reference. Study 2 timing is measured
against the cue, and Study 1 "actual" breath turns come from the belt
waveform. Six participants is a small sample: read the effects as
consistent within these people, not as population estimates.

## Study 2: training modes (`study2/`)

Six participants (P002–P007) breathed Gentle (3/3 s), Abdominal (4/2/6 s) and
Retention (4/4/6 s) in three modes:
- *game + belt*: the character follows their breath
- *game (pacer)*: the same game, but the character follows the cue
- *cue only*: a circle and a countdown, no game

After the fixed selection rules, 19 participant × pattern blocks remained
(57 runs, 750 cued breath turns). Participants are weighted equally.

| | Game + belt | Game (pacer) | Cue only |
|---|---|---|---|
| Turns on time | 73 % | 57 % | 63 % |
| Turns missed | 3 % | 18 % | 21 % |
| Median onset offset (belt − cue) | +0.17 s | +0.50 s | +0.38 s |

**Game + belt against the pacer:**
- on time: +16 points, 95 % CI [+3, +29], better for 6 of 6 participants,
  Holm p = 0.033
- missed: −16 points, Holm p = 0.032

**Game + belt against cue only:**
- missed: −18 points, Holm p = 0.011
- phase agreement: +14 points, p = 0.002
- breath depth more even: CV −0.08, p = 0.009
- on time: +10 points, but only 3 of 6 participants improved, p = 0.14 (not
  significant)
- slightly more early turns

The differences hold when adjusting for run order, when dropping each
participant's first run, and when leaving out any one participant. The
exception is "on time vs cue only", which shrinks to +1 when first runs are
dropped. In short: belt feedback made breathing turns more decisive (far
fewer missed turns), rather than faster.

**Belt signal:**
- every analysed run had at least 90 % valid signal; 55 of 57 had at least 98 %
- the Fit Check passed in 7 of 10 attempts
- short spikes above 20 per minute occurred in 5 of 65 completed runs, all
  after at least 12 minutes of wear

| File | Shows |
|---|---|
| `fig_primary_outcomes` | on-time and missed rates per mode, one line per participant |
| `fig_paired_differences` | game + belt minus each other mode, every measure, with 95 % CIs |
| `fig_outcomes_offsets` | share of on time / early / late / missed per mode, and onset-offset histograms |
| `fig_wearable_signal` | breath span and valid-signal share per participant and mode |
| `fig_example_traces` | example belt traces (P007, Gentle) in the three modes against the cue |
| `fig_game_v2` | the game screens: Fit Check, game + belt, pacer, cue only |
| `fig_belt_methods` | Study 1 methods on Study 2: detection latency per pattern, character latency per participant, spikes against wear time |
| `conditions/` | the full per-run figure set (error matrices, timelines, learning, signal analyses) with `report.md` |
| `balanced_report.md` | the selection (every dropped run and why) and every comparison, per participant |
| `tables.md` | the paper tables: participants, outcomes per mode, robustness |
| `belt_methods_summary.md` | detection, character latency and clean-run tables |
| `numbers.json` | every number quoted in the paper |
| `selection.csv` | the runs that entered the comparison |

## Study 1: belt and detector characterisation (`study1/`)

September 2026 pilot participants P01–P06, regenerated from the raw logs.
The numbers match the September report.

**Preload:** at 20 % preload (P01), the frozen detector `pc-stable-v1`
agreed with the waveform phase in 0.84 of samples (balanced), with 94 %
coverage. It confirmed a turn 0.9 s (in) and 1.0 s (out) after it happened.

**Fast breathing:** at 3 s phases (P05), agreement was 0.75 and latency 0.75 s.
Detection takes about a quarter of a phase, so the detector is used for
measurement, not for moving the character.

**Character control:** on identical data, the final control (amplitude,
median-3 + 1.0 s line fit + 0.13 s play-out) reverses 0.60 s after a breath
turn. The v1.0 phase control took 1.14 s, and the final control has fewer
stops. In Study 2 the same replay gives 0.73 s against 1.24 s, faster for
every participant.

| File | Shows |
|---|---|
| `assets/preload.png` | spikes, belt / cued breathing rate and phase agreement at 10 / 15 / 20 % preload (P01) |
| `assets/wear_ab.png` | the same protocol with the belt worn twice (P03, Wear A/B) |
| `assets/belt_use.png` | spikes per minute against minutes of continuous belt use (P03; P04 → P05 on the same belt) |
| `assets/char_latency.png` | live character latency per breath turn in each session, by control version |
| `capture_P01_*/`, `capture_P05_*/` | one recording each: raw signal, slope, phase, 2×2 agreement, detection latency |
| `controls/` | character controls replayed on the same data (`summary.md`, per participant and an example trace) |
| `detectors/` | `pc-stable-v1` against peak/valley detectors (`clean_segment_summary.md`, `delay_tradeoff.png`) |
| `survey/session_survey.csv` | per-session quality, agreement and latency |

## Methods

**Study 2: scoring.** Every Challenge run is re-evaluated offline with the
evaluator the game uses (`core/rhythm.py`, `rhythm-metrics-v2`). Each cued
breath turn (start of breathing in or out) is:
- *on time*: the belt turned the same way within ±1.25 s of the cue
  (±min(1.25 s, 0.45 × min(in + hold, out)), which is ±1.25 s for all three
  patterns)
- *too early* or *too late*: the belt turned outside the window, but before
  the next cued turn
- *missed*: no such belt turn

Secondary measures:
- the onset offset (belt turn minus cue)
- phase agreement: the share of samples where the detected phase matches the
  cue, after moving the detector output back by its 0.7 s confirmation delay
- depth variation: the coefficient of variation of the per-breath span
- valid-signal share

**Study 2: selection and statistics.** The rules were fixed in advance and
never look at a run's mode or result:
1. drop runs with less than 90 % valid signal
2. per participant × pattern × mode, keep the first passing run
3. keep a pattern for a participant only if all three modes remain
4. average each participant over their patterns, and weight participants
   equally

Statistics:
- differences, game + belt minus each other mode, with 95 % t-intervals
  over participants
- permutation p-values: mode labels shuffled within each participant ×
  pattern block, 20 000 times
- Holm correction over the 4 primary tests (on-time and missed rates, each
  against pacer and against cue only)
- robustness checks: run-order adjustment, dropping first runs, leaving one
  participant out

**Study 1 (and its replication on Study 2).** Without an airflow
reference, the actual breath phase comes from the belt waveform:
- the waveform is smoothed without delay (a ±0.3 s mean applied twice)
- turning points are confirmed after a 20 % retrace of the breath span

Measured against this reference:
- agreement and coverage of `pc-stable-v1`
- detector latency L_det
- character latency L_char: from the breath turn to a visible character
  reversal (3 % of travel), replayed on the same data for each character
  control
- spikes: more than 25 counts above the 7-sample median
- clean runs: the belt breathing rate is 0.75–1.35 × the cued rate
