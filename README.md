# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/lanayahere/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/lanayahere/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).
`main.py` (Python 3.13, standard library only) reads one JSON line per `.in`
file (`timestamps` + `values`) and writes one JSON line per `.out` file with
`label` and `onset_time`.

## Labels

- `sustained_rise` — the baseline keeps rising to the end (linear,
  accelerating, two-stage, or slowing but still rising).
- `step_stable` — a persistent higher plateau (abrupt, across an inactive
  period, or a finite ramp).
- `spike_recovery` — a genuine multi-reading, multi-day elevation that peaks
  and then recovers fully or mostly toward the earlier baseline.
- `no_change` — essentially unchanged; temporary effects alone do not count.
- `insufficient_data` — rules A / B / C of the brief (too few active
  readings, active span under 14 days, or a clear upward departure only at
  the very end with 2–5 elevated readings inside 7 days).

## How it works

All work is done in log10 amplitude space.

1. **Floor separation** — inactive periods log low floor readings. The
   largest log-gap in the sorted values splits floor from active readings:
   a gap of ≥ 0.7 dex (5×) is decisive, or a smaller gap (≥ 0.18 dex) when
   the low cluster is interleaved in time with the rest (a duty-cycled
   floor; a genuine step is never interleaved).
2. **Glitch removal** — a leave-one-out Hampel-style test on active
   log-values; an isolated reading far from consistent neighbours is
   replaced by the local median for level work (its timestamp is kept, so
   counts and spans still include it, per the brief).
3. **Baseline and noise** — robust sigma from successive differences of the
   de-glitched log values, and a centred rolling median as the smoothed
   series.
4. **Dedicated spike scan (first)** — the global peak of the smoothed
   series versus the baseline, with a recovery test, a near-peak duration
   test, and a restart guard. Onset is found by a two-stage walk-back
   (core at half the peak elevation, then back against the local baseline)
   so a cycle peak just before the spike does not drag the onset back.
5. **Changepoint scan** — a one-sided two-sample statistic on prefix sums
   of the de-glitched log values, with the brief's confirmation minimums
   (≥ 6 readings / ≥ 10 days before, ≥ 7 readings / ≥ 14 days after).
6. **Onset search** — the first persistent crossing of the baseline plus a
   threshold, with a sustained-elevation check over the next 14 days.
   The onset is the bracketing gap between the adjacent active readings
   (biased toward the first elevated reading for gaps over 8 days, where
   the checker's ±4-day bracket tolerance is narrowest).
7. **Shape classification** — spike (rise then recovery), rise (level still
   climbing late in the post period), or step (flat plateau).
8. **Rules A / B / C** — checked exactly as written in the brief,
   including the ambiguous zone between rule C and confirmation.

## Validation

- Public examples: **8/8 pass** (all labels and onsets).
- Synthetic set (60 cases generated from the brief — all 5 labels ×
  temporary effects × rules A/B/C edge cases): **60/60 labels correct**;
  onset errors mean 2.8 days, median 1.1 days. The three worst onset
  errors are very slow accelerating rises (an x² rise starts flat, so any
  threshold crossing lands late); the fast accelerating rise in the public
  examples is detected exactly.
- Worst-case timing: **0.43 s** on a 30,000-point case (cap is 1.2 s).

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## License

MIT — see `LICENSE`.
