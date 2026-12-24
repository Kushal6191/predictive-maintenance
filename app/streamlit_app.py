"""Alert threshold explorer. Reads the committed evaluation outputs; nothing is refitted here.

Run:  streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from predmaint.explorer import compare  # noqa: E402
from predmaint.models import LABELS  # noqa: E402

st.set_page_config(page_title="Alert threshold explorer", layout="wide")
st.title("Alert threshold explorer")
st.caption(
    "NASA C-MAPSS turbofan data (simulated run-to-failure engines). Thresholds are always picked on the validation engines; "
    "the test columns show what that threshold did on engines held out whole. The test numbers are read-only: do not tune the sliders to them."
)

curves = pd.read_csv(ROOT / "evaluation" / "threshold_curves.csv")
policy = st.radio("How to choose the threshold", ["Recall target", "Minimum cost"], horizontal=True)
if policy == "Recall target":
    value = st.slider("Failure recall to reach on validation engines", 0.50, 1.00, 0.90, 0.01)
    table = compare(curves, "recall", value)
else:
    value = st.slider("Cost of a missed failure, in false-alert units (an assumption)", 1.0, 200.0, 20.0, 1.0)
    table = compare(curves, "cost", value, ratio=value)

table["method"] = table["method"].map(LABELS)
st.dataframe(
    table.rename(columns={
        "method": "Method", "threshold": "Threshold", "val_recall": "Validation recall",
        "val_false_alerts_per_100": "Validation false alerts per 100 engines", "test_recall": "Test recall",
        "test_false_alerts_per_100": "Test false alerts per 100 engines", "test_cost": "Test cost per engine",
    }).round(3),
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "A false alert is an alert more than 50 cycles before failure. A catch needs an alert 10 to 50 cycles before failure. "
    "A threshold is a log-odds value for the learned models and a raw sensor or cycle value for the rules."
)
