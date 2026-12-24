Test engines: 142 of 709 (held out whole, never used to fit anything or choose a threshold). Alert thresholds were chosen on validation engines for 90% recall.

| Method | Test recall (95% CI) | Test false alerts per 100 engines (95% CI) | Median warning cycles (95% CI) | Validation recall / false alerts per 100 |
|---|---:|---:|---:|---:|
| Gradient boosting, rolling features | 0.87 (0.82 to 0.92) | 1.4 (0.0 to 3.5) | 21 (19 to 22) | 0.90 / 0.0 |
| Age rule | 0.96 (0.92 to 0.99) | 254.9 (209.9 to 303.5) | 39 (37 to 40) | 0.91 / 219.7 |
| Best single sensor | 0.96 (0.93 to 0.99) | 8.5 (4.2 to 13.4) | 24 (22 to 26) | 0.90 / 10.6 |
| Smoothed best sensor | 0.94 (0.90 to 0.98) | 11.3 (6.3 to 16.9) | 24 (22 to 26) | 0.90 / 13.4 |
| Composite health index (comparator) | 0.95 (0.92 to 0.99) | 3.5 (0.7 to 7.0) | 19 (18 to 22) | 0.90 / 4.2 |
| Logistic regression, current cycle | 0.96 (0.92 to 0.99) | 6.3 (2.1 to 11.3) | 26 (24 to 28) | 0.92 / 2.8 |
| Logistic regression, rolling features | 0.91 (0.86 to 0.96) | 3.5 (0.0 to 8.5) | 18 (17 to 19) | 0.90 / 0.7 |
| Gradient boosting, current cycle | 0.89 (0.84 to 0.94) | 2.1 (0.0 to 5.6) | 21 (19 to 23) | 0.90 / 0.0 |

| # | Pre-declared criterion | Result on test engines | Verdict |
|---|---|---|---|
| S1 | False alerts down at least 20% vs comparator (Composite health index), test recalls within 5 points | 60% (95% CI 0% to 100%); 2 vs 5 false alerts in 142 engines; test recall 0.87 vs 0.95 | **Missed** |
| S2 | Lower end of the 95% interval of the reduction above 0 | lower end 0% | **Missed** |
| S3 | Median warning cycles reported with an interval | 21 (model) vs 19 (comparator); difference 2.0 (-1.0 to 4.0) | Reported |
| S4 | Test ECE of the calibrated boosting probabilities at most 0.05 | 0.004 (95% CI 0.001 to 0.010) | **Met** |
| S5 | Lower mean test cost than the comparator at r = 20, each at its validation cost-minimising threshold (interval below 0) | 0.46 vs 0.45 per engine (recall 0.98 vs 0.99); difference 0.01 (-0.18 to 0.33) | **Missed** |
