# Design and success criteria, declared before any model was trained

This file was committed **before** any model was fitted or scored. It is the first commit after the data, so `git log` shows what was fixed in advance. Any change made after seeing results is listed in the README under "Changes after seeing results".

## Question

On a public run-to-failure benchmark, can a model on rolling sensor features raise fewer false alerts than the best hand-written sensor or age rule, at the same failure recall, when whole engines are held out?

## Spec target (portfolio project 35)

> Target 20% fewer false alerts at matched failure recall; report median warning cycles.

## Data and splits

- NASA C-MAPSS training files FD001 to FD004 pooled: 709 engines, each run to failure (see `data/PROVENANCE.md`). Engine ids are prefixed with the subset, because unit numbers repeat across subsets.
- **Split by engine, never by row.** 60% train, 20% validation, 20% test, stratified by subset, seed 2026. Counts are fixed by rounding within each subset.
- Train fits sensor selection, per-condition normalisation, models and calibration inputs. Validation fits calibration, picks hyper-parameters (none are tuned unless disclosed) and picks every alert threshold. **Test is scored once**, after every choice is frozen.
- Development before the single test run used the validation engines only.

## Alert definition (used by every method)

- The model or rule produces a score at every cycle, using only that cycle and earlier ones. An alert fires when the score is at or above a threshold.
- Failure horizon **H = 50 cycles**. Minimum useful lead time **L_min = 10 cycles**.
- The first alert at a cycle with remaining useful life (RUL) in [L_min, H] is a **true alert**: the failure is **caught** and the engine leaves service. Its **warning cycles** equal its RUL at that cycle.
- An alert with RUL above H is a **false alert** (premature inspection). The engine continues; alerts are locked out for **20 cycles** while the inspection happens.
- An alert with RUL below L_min is **too late** and counts as a missed failure, as does an engine that never alerts in the window.
- **Recall** = caught engines / engines. **False alerts per engine** = false alerts / engines.

## Methods compared

Rule baselines (no learned model beyond choosing a sensor on train): **age rule** (cycle count), **best single sensor** (picked on train), **smoothed best sensor** (10-cycle trailing mean), **composite health index** (mean of the four best oriented sensors, 10-cycle trailing mean).
Learned baselines: **logistic regression on current-cycle sensors**, **logistic regression on rolling features**, **gradient boosting on current-cycle sensors**.
Proposed: **gradient boosting on rolling features** (trailing means, spread, slope, change from the engine's own start, age).

The **comparator** for the headline claim is the rule baseline with the fewest validation false alerts at the validation recall target. It is chosen on validation, not test.

## Operating points

1. **Recall target (the spec framing).** Each method's threshold is the one with the fewest false alerts among those with validation recall of at least **0.90**.
2. **Cost framing.** Missed failure costs **r = 20** units, a false alert 1 unit, a caught failure 0. The threshold minimises mean validation cost. r is an assumption, not a measured cost; r in {5, 10, 20, 50, 100} is shown as a sensitivity.

## Success criteria (fixed now)

| # | Criterion | Counts as met when |
|---|---|---|
| S1 | **Headline (spec).** Relative reduction in false alerts per engine, boosting on rolling features vs the comparator, both at their validation-chosen recall-target thresholds, test engines | point estimate at least 20%, **and** the two test recalls within 5 percentage points of each other (otherwise "matched" fails and I say so) |
| S2 | Strength of evidence for S1 | lower end of the 95% engine-bootstrap interval of the reduction is above 0 |
| S3 | Median warning cycles reported for each method, with a bootstrap interval | reported; no numeric target in the spec |
| S4 | Calibration of the boosting probabilities on test | expected calibration error (10 equal-frequency bins) of at most 0.05 after validation calibration |
| S5 | Cost framing | boosting on rolling features has lower mean test cost at r = 20 than the comparator, interval reported |

Failing a criterion is reported as a miss.

## Uncertainty

Engine-level bootstrap, 2,000 resamples of test engines, paired across methods, percentile 95% intervals. A secondary check repeats the whole pipeline over 20 other random engine splits (new seeds) and reports how often S1 holds. That check is descriptive; it does not change the primary split.

## Ablations (reported on test, descriptive only, nothing is chosen from them)

Remove age; remove rolling statistics (current sensors plus age); remove the slope; remove change-from-start; skip per-condition normalisation; replace boosting with logistic regression. Sensitivity of S1 to H in {30, 50, 75}, L_min in {5, 10, 20} and the lockout in {10, 20, 40}.

## Not done on purpose

No synthetic data. No deep sequence models. No use of the official truncated test files. No tuning of the boosting settings unless disclosed in the README.
