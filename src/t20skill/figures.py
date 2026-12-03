"""README figures, drawn only from the tables in results/v2 (no data needed)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES, RESULTS

BLUE, ORANGE, GREEN, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#2f9e6b", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "ytick.major.size": 0,
    }
)
SIDE = {"bat": "Batting", "bowl": "Bowling"}


def point(ax, y, r, lo, hi, color, marker="o", text=None):
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="butt", zorder=2)
    ax.scatter(r, y, s=46, color=color, marker=marker, edgecolor="white", lw=1.2, zorder=3)
    if text is not None:
        ax.annotate(
            text,
            (hi, y),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=MUTED,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
        )


def finish(fig, name, title, handles=None):
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=11, weight="bold")
    if handles:
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.005, 0.935),
            ncol=len(handles),
            frameon=False,
            fontsize=8,
        )
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=160, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def key(label, color, marker="o"):
    return plt.Line2D([], [], color=color, marker=marker, lw=2, ms=6, markeredgecolor="white", label=label)


def repeatability():
    """Adjusted minus raw repeatability, season-corrected, with the plan's equivalence band."""
    F = pd.read_csv(RESULTS / "repeatability_fair.csv").assign(sample="Other leagues (primary)")
    C = pd.read_csv(RESULTS / "repeatability_compare.csv")
    C = C[
        (C.design == "adjacent")
        & (C.adjust == "season")
        & (C.rating == "joint")
        & C.comparison.isin(["runs_residual-strike_rate", "runs_residual-economy", "full_residual-raw_net"])
    ]
    C = C.assign(
        adjusted=C.comparison.str.split("-").str[0], raw=C.comparison.str.split("-").str[1], sample="IPL (already seen)"
    )
    rows = [
        ("runs_residual", "Context-adjusted runs vs strike rate / economy"),
        ("full_residual", "Runs and wickets vs runs minus wickets, unadjusted"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharex=True)
    fig.subplots_adjust(left=0.27, right=0.975, top=0.74, bottom=0.17, wspace=0.6)
    for ax, side in zip(axes, SIDE):
        labels = []
        for i, (col, text) in enumerate(rows[::-1]):
            for j, (src, colr, mk) in enumerate(((F, BLUE, "o"), (C, ORANGE, "s"))):
                s = src[(src.side == side) & (src.adjusted == col)]
                s = s[s.raw.isin(["strike_rate", "economy"])] if col == "runs_residual" else s[s.raw == "raw_net"]
                if len(s):
                    r = s.iloc[0]
                    point(ax, i + (0.16 if j == 0 else -0.16), r["diff"], r.lo, r.hi, colr, mk, f"{r['diff']:+.2f}")
            labels.append(text)
        ax.axvspan(-0.15, 0.15, color=GRID, alpha=0.55, lw=0, zorder=0)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(range(len(rows)), [t for _, t in rows[::-1]])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(SIDE[side], loc="left", fontsize=9)
        ax.set_xlabel("Adjusted minus raw: difference in season-to-season correlation", fontsize=8)
        ax.set_xlim(-0.4, 0.4)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    finish(
        fig,
        "repeatability.png",
        "Once era drift is removed, adjustment costs little repeatability",
        [
            key("Other leagues, primary test", BLUE),
            key("IPL, already seen", ORANGE, "s"),
            plt.Line2D([], [], color=GRID, lw=8, label="Equivalence band ±0.15"),
        ],
    )


def forecast():
    T = pd.read_csv(RESULTS / "forecast.csv")
    T = T[T.group == "all"].set_index(["target", "side", "predictor"])
    M = pd.read_csv(RESULTS / "marcel.csv").set_index(["target", "side", "model"])
    Cc = pd.read_csv(RESULTS / "noise_ceiling.csv")
    Cc = Cc[(Cc.statistic == "runs_residual")].set_index(["side", "estimator"])
    models = [
        ("marcel", "Three-season weighted average (Marcel)"),
        ("runs_all", "Shrunk runs per ball, eight leagues"),
        ("ss_mean", "Skill that drifts (state space)"),
        ("linear_blend", "Linear blend"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.29, right=0.975, top=0.79, bottom=0.12, wspace=0.08)
    for ax, side in zip(axes, SIDE):
        lo_c, hi_c = Cc.loc[(side, "balanced"), "ceiling"], Cc.loc[(side, "cluster"), "ceiling"]
        ax.axvspan(min(lo_c, hi_c) - 0.01, max(lo_c, hi_c) + 0.01, color=GRID, alpha=0.55, lw=0, zorder=0)
        for i, (m, _) in enumerate(models[::-1]):
            for dy, tgt, colr, mk in ((0.16, "y_runs", BLUE, "o"), (-0.16, "y_full", ORANGE, "s")):
                if m == "marcel":
                    if tgt == "y_runs":
                        r = M.loc[("y_runs", side, "marcel")]
                        point(ax, i + dy, r.r, r.lo, r.hi, colr, mk, f"{r.r:.2f}")
                    continue
                r = T.loc[(tgt, side, m)]
                point(ax, i + dy, r.r, r.lo, r.hi, colr, mk, f"{r.r:.2f}")
        ax.set_yticks(range(len(models)), [t for _, t in models[::-1]])
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.1, 0.75)
        ax.set_title(
            f"{SIDE[side]} ({int(T.loc[('y_runs', side, 'runs_all')].n)} player-seasons)", loc="left", fontsize=9
        )
        ax.set_xlabel("Correlation with next season, within season", fontsize=8)
    finish(
        fig,
        "forecast.png",
        "Next-season skill: runs forecast moderately, runs plus wickets weakly",
        [
            key("Runs only", BLUE),
            key("Runs and wickets", ORANGE, "s"),
            plt.Line2D([], [], color=GRID, lw=8, label="Ceiling for runs, two corrected estimators"),
        ],
    )


def main():
    repeatability()
    forecast()
