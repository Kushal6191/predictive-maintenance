"""Static SVG charts. Colours follow the entity (a method keeps its colour in every chart)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .models import LABELS, RULE_METHODS  # noqa: E402

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
# Reference categorical palette, in order; the proposed model gets slot 1 and the comparator slot 2.
COLOR = {
    "gbm_rolling": "#257de0",
    "composite_rule": "#f47230",
    "logreg_rolling": "#00b894",
    "gbm_current": "#6a4ce2",
    "logreg_current": "#ee7fac",
    "smoothed_sensor_rule": "#008a17",
    "sensor_rule": "#f2a600",
    "age_rule": "#8a8a8a",
}
ORDER = ["gbm_rolling", "logreg_rolling", "gbm_current", "logreg_current", "composite_rule", "smoothed_sensor_rule", "sensor_rule", "age_rule"]


def _style() -> None:
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "predictive-maintenance",
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
        }
    )


def _save(fig, path: Path) -> None:
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": "predictive-maintenance"}, bbox_inches="tight")
    plt.close(fig)


def _ls(name: str) -> str:
    return "--" if name in RULE_METHODS else "-"


def tradeoff(R: dict, path: Path) -> None:
    """Test false alerts per 100 engines against recall, one curve per method; dots mark validation-chosen points."""
    _style()
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for n in ORDER:
        run = R["runs"][n]
        o = run.test
        rec, fa = o.recall(), 100 * o.fa_per_engine()
        order = np.argsort(rec, kind="mergesort")
        r_s, f_s = rec[order], fa[order]
        env = np.minimum.accumulate(f_s[::-1])[::-1]  # fewest false alerts at this recall or better
        ax.plot(r_s, env, _ls(n), color=COLOR[n], lw=2.4 if n == "gbm_rolling" else 1.6, label=LABELS[n], zorder=3 if n == "gbm_rolling" else 2, drawstyle="steps-post")
        g = run.recall_choice.index
        ax.plot(rec[g], fa[g], "o", color=COLOR[n], ms=8, mec=SURFACE, mew=1.5, zorder=4)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlim(0.5, 1.005)
    ax.set_ylim(0, 1000)
    ax.set_yticks([0, 1, 10, 100, 1000])
    ax.set_yticklabels(["0", "1", "10", "100", "1000"])
    ax.set_xlabel("Failure recall on test engines (curve read off the test set, not a test result for a chosen threshold)", fontsize=8.5)
    ax.set_ylabel("False alerts per 100 engines (log scale above 1)")
    ax.set_title("Test engines: fewest test false alerts at each test recall floor (selected on test, exploratory)\n(dots: the threshold chosen on validation for the recall target)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _save(fig, path)


def warning(R: dict, path: Path) -> None:
    """Warning cycles for the failures each method caught, at its validation-chosen recall-target threshold."""
    _style()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    data, labels = [], []
    for n in reversed(ORDER):
        run = R["runs"][n]
        w = run.test.warning[:, run.recall_choice.index]
        data.append(w[np.isfinite(w)])
        labels.append(LABELS[n])
    bp = ax.boxplot(data, orientation="horizontal", tick_labels=labels, patch_artist=True, widths=0.55, whis=(5, 95), showfliers=False)
    for patch, n in zip(bp["boxes"], reversed(ORDER)):
        patch.set(facecolor=COLOR[n], edgecolor=SURFACE, alpha=0.9)
    for m in bp["medians"]:
        m.set(color=INK, lw=2)
    for el in bp["whiskers"] + bp["caps"]:
        el.set(color=MUTED)
    for i, d in enumerate(data, start=1):
        ax.text(52, i, f"median {np.median(d):.0f}", va="center", fontsize=8.5, color=INK)
    ax.axvspan(0, R["cfg"].min_lead, color=GRID, alpha=0.7, lw=0)
    ax.set_xlim(0, 66)
    ax.set_xlabel(f"Warning cycles (box: quartiles; whiskers: 5th to 95th percentile; grey: under {R['cfg'].min_lead})")
    ax.set_title("Warning given on caught failures, test engines", loc="left", fontsize=10.5)
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def calibration(R: dict, path: Path) -> None:
    """Reliability of the rolling-feature model's probabilities of failing within the horizon, test rows."""
    _style()
    b = R["calibration_bins"]
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":", label="perfect")
    for kind, lab, col, mk in (("uncalibrated", "Boosting, before Platt scaling", "#8a8a8a", "s"), ("platt_on_validation", "Boosting, after Platt scaling on validation", COLOR["gbm_rolling"], "o")):
        d = b[(b["method"] == "gbm_rolling") & (b["probabilities"] == kind)]
        ax.plot(d["mean_predicted"], d["observed_rate"], "-" + mk, color=col, ms=6, lw=1.6, mec=SURFACE, label=lab)
    ax.set_xlabel("Mean predicted probability (decile of test rows)")
    ax.set_ylabel("Observed share failing within the horizon")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_title(f"Reliability, test rows (horizon {R['cfg'].horizon} cycles)", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _save(fig, path)


def cost(R: dict, path: Path) -> None:
    """Mean test cost per engine against the assumed cost of a missed failure; thresholds re-chosen on validation per ratio."""
    _style()
    d = R["cost_sweep"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for n in ["gbm_rolling", "logreg_rolling", "gbm_current", "composite_rule", "age_rule"]:
        x = d[d["method"] == n].sort_values("ratio")
        ax.plot(x["ratio"], x["cost"], "-o" if n not in RULE_METHODS else "--o", color=COLOR[n], lw=2.2 if n == "gbm_rolling" else 1.5, ms=6, mec=SURFACE, label=LABELS[n])
    ax.plot(R["never_alert"]["ratio"], R["never_alert"]["never_alert_cost"], ":", color=MUTED, label="Never alert (every failure missed)")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0", "0.1", "1", "10", "100"])
    ax.set_xticks(list(R["cfg"].cost_ratios))
    ax.set_xticklabels([f"{r:g}" for r in R["cfg"].cost_ratios])
    ax.set_xlabel("Cost of a missed failure, in false-alert units (an assumption)")
    ax.set_ylabel("Mean cost per engine, false-alert units")
    ax.set_title("Test cost at the threshold that minimises validation cost", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _save(fig, path)


def traces(R: dict, path: Path) -> None:
    """Calibrated failure probability over one test engine per subset, with the threshold and the true action window."""
    _style()
    prep, runs, cfg = R["prep"], R["runs"], R["cfg"]
    test = prep.tables["test"]
    run = runs["gbm_rolling"]
    thr = run.recall_choice.threshold
    eng = R["test_engines"]
    picks = []
    for sub in sorted(eng["subset"].unique()):
        d = eng[eng["subset"] == sub].sort_values(["life_cycles", "engine"], kind="mergesort")
        picks.append(int(d.index[len(d) // 2]))  # median-life engine of the subset
    fig, axes = plt.subplots(len(picks), 1, figsize=(7.6, 1.9 * len(picks)), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, picks):
        s, e = test.bounds[k]
        cyc = test.cycle[s:e]
        p = 1 / (1 + np.exp(-run.score_test[s:e]))
        ax.axvspan(cyc[-1] - cfg.horizon, cyc[-1] - cfg.min_lead, color="#cfe3fa", lw=0)
        ax.plot(cyc, p, color=COLOR["gbm_rolling"], lw=1.6)
        ax.axhline(1 / (1 + np.exp(-thr)), color=COLOR["composite_rule"], lw=1.2, ls="--")
        ax.set_ylim(-0.03, 1.03)
        ax.text(0.01, 0.8, f"{R['test_engines'].loc[k, 'engine']}", transform=ax.transAxes, fontsize=9, color=INK)
        ax.set_ylabel("P(fail within\nhorizon)", fontsize=8.5)
    axes[-1].set_xlabel("Cycle")
    axes[0].text(0.99, 0.55, f"blue band: RUL {cfg.min_lead} to {cfg.horizon} (an alert here is a catch)\ndashed: validation-chosen threshold", transform=axes[0].transAxes, ha="right", fontsize=8, color=MUTED)
    axes[0].set_title("Rolling-feature model on one median-life test engine per subset", loc="left", fontsize=10.5)
    _save(fig, path)


def resplits(R: dict, path: Path) -> None:
    """False alerts per 100 engines for the model and the comparator across the other random engine splits."""
    _style()
    d = R["resplits"].sort_values("split_seed")
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(d))
    for i in x:
        ax.plot([i, i], [d["comp_fa_per_100"].iloc[i], d["model_fa_per_100"].iloc[i]], color=GRID, lw=2, zorder=1)
    ax.plot(x, d["comp_fa_per_100"], "o", color=COLOR["composite_rule"], ms=8, mec=SURFACE, mew=1.5, label="Best rule baseline chosen on validation", zorder=3)
    ax.plot(x, d["model_fa_per_100"], "o", color=COLOR["gbm_rolling"], ms=8, mec=SURFACE, mew=1.5, label="Rolling-feature boosting", zorder=3)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(0, 200)
    ax.set_yticks([0, 1, 10, 100])
    ax.set_yticklabels(["0", "1", "10", "100"])
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in d["split_seed"]], rotation=90, fontsize=8)
    ax.set_xlabel("Split seed")
    ax.set_ylabel("Test false alerts per 100 engines")
    ax.set_title("Repeated holdouts of the model-vs-rule comparison (overlapping, descriptive)", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _save(fig, path)


def write_all(R: dict, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    names = {"tradeoff.svg": tradeoff, "warning_cycles.svg": warning, "calibration.svg": calibration, "cost.svg": cost, "traces.svg": traces, "resplits.svg": resplits}
    for n, f in names.items():
        f(R, out / n)
    return list(names)
