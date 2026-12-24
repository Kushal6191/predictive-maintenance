"""Deviations from docs/PREDECLARATION.md, in the order they happened. Printed in the report and the README."""

CHANGES = """\
Nothing below was decided after looking at test engines. Before the single test run, all development used validation engines only; end-to-end runs of the whole pipeline used a copy of the data with the 142 test engines removed (`python run.py dev`).

1. **Alert score is the log-odds, not the probability.** Probabilities of the logistic and boosting models saturate at 1.0 and create ties in the alert threshold, so alerts threshold the Platt-scaled log-odds instead. Probabilities are still what calibration is judged on. Ranking is unchanged.
2. **Undefined bootstrap ratios.** The relative reduction is undefined in a resample where the comparator raises no false alerts. I score it 0 if the model also raises none and -1 if the model raises some, so the interval is conservative. Settled in development, before the test run.
3. **Validation showed the primary setting is nearly saturated.** Before the test run, validation engines showed that at the pre-declared setting (horizon 50, minimum lead 10, 90% recall) the rolling-feature model and several others raise almost no false alerts, so the relative reduction rests on a handful of alerts. I did **not** change the primary setting or the criteria. I added, as clearly labelled non-primary analyses: a harder alert definition (horizon 100, minimum lead 30) in the sensitivity table, a sweep of the recall target (0.80 to 0.98) with the comparator re-picked on validation each time, and a curve read-off of false alerts at matched *test* recall. Adding these after seeing validation results means they are exploratory.
4. **S5 implementation.** The pre-declared S5 uses the cost-minimising threshold. My first draft scored it at the recall-target threshold; fixed before the test run so S5 matches the declaration.
5. **Boundary tolerance.** A reduction of exactly 20% evaluated to 0.19999999999999996 in floating point; the S1 test now uses a 1e-9 tolerance.
6. **Not tuned.** The boosting settings in `predmaint/config.py` are the ones written before any model was fitted. No hyper-parameter search was run.
"""
