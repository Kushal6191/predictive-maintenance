"""Regenerate every output in evaluation/ (and the results block in README.md) from the code and data."""

import sys
from pathlib import Path

from threadpoolctl import threadpool_limits

from predmaint.pipeline import PRIMARY
from predmaint.report import build
from predmaint.changes import CHANGES

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    root = Path(__file__).resolve().parent
    out = root if mode == "full" else Path(sys.argv[2])
    with threadpool_limits(limits=1):
        R = build(out, changes=CHANGES, mode=mode, readme=(mode == "full"))
    h = R["headline"]
    print(f"Comparator (fewest validation false alerts at the recall target): {R['comparator']}")
    print(f"Test false alerts per 100 engines: model {h['model_fa_per_100']:.1f}, comparator {h['comp_fa_per_100']:.1f}; "
          f"test recall {h['model_recall']:.3f} vs {h['comp_recall']:.3f}")
    print(f"Reduction {h['reduction']:.1%} (95% CI {h['reduction_lo']:.1%} to {h['reduction_hi']:.1%}); S1 met: {h['s1_met']}, S2 met: {h['s2_met']}")
    print(f"Median warning cycles: model {h['model_median_warning']:.0f}, comparator {h['comp_median_warning']:.0f}")
