"""
MetricMind Evaluation — Likert Visualisation Script
====================================================
Generates diverging stacked horizontal bar charts (centred at Neutral) for the
five-point Likert responses, with participant counts labelled on each segment.

Outputs (vector PDF for LaTeX + PNG preview):
    likert_constructs.pdf / .png  — the 3 construct composites, Condition A vs B

Usage:
    python likert_plots.py
(reads the same two Microsoft Forms exports as analysis.py)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ── Shared configuration (kept consistent with analysis.py) ───────────────────
LIKERT_MAP = {
    "Strongly Disagree": 1, "Disagree": 2, "Neutral": 3, "Agree": 4, "Strongly Agree": 5,
}
LEVELS = ["Strongly Disagree", "Disagree", "Neutral", "Agree", "Strongly Agree"]
COLORS = ["#D7191C", "#FDAE61", "#BFBFBF", "#2C7FB8", "#1A9641"]

ID_COL = "Please enter Participant ID provided to you by the researcher"

# Raster resolution for PNG previews (the PDFs are vector and unaffected).
PNG_DPI = 300

EVAL1_Q_FRAGMENTS = {
    "Q1": "I understood the current state of the team",
    "Q2": "I could identify what the most pressing concern was",
    "Q3": "I understood what the key metrics were telling me",
    "Q4": "I had a clear picture of the team",
    "Q5": "I could interpret the data without significant mental effort",
    "Q6": "Processing the information presented required little mental effort",
    "Q7": "I could work through the information without feeling overloaded",
    "Q8": "I considered the impact of my decision on team wellbeing",
    "Q9": "The information shown on the interface made it easy to factor team wellbeing",
    "Q10": "I considered the impact of my decision on the technical health",
    "Q11": "The interface made it easy to factor the technical health",
}

# Construct groupings (top-level only, as reported in Table 8.4).
CONSTRUCTS = {
    "Cognitive Load": ["Q5", "Q6", "Q7"],
    "Perceived Understanding": ["Q1", "Q2", "Q3", "Q4"],
    "Sustainability Awareness": ["Q8", "Q9", "Q10", "Q11"],
}
# Order items by construct for the item-level figure.
ITEM_ORDER = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11"]

# Output filename stem per construct for the per-construct figures.
CONSTRUCT_OUTFILES = {
    "Cognitive Load":           "likert_cognitive_load",
    "Perceived Understanding":  "likert_perceived_understanding",
    "Sustainability Awareness": "likert_sustainability_awareness",
}

# Condition B (highlight) bar colour per construct; Condition A stays neutral grey.
CONSTRUCT_BAR_COLORS = {
    "Cognitive Load":           "#6A51A3",   # purple
    "Perceived Understanding":  "#2C7FB8",   # blue
    "Sustainability Awareness": "#1A9641",   # green
}


def find_col(df, fragment):
    matches = [c for c in df.columns if fragment.lower() in c.lower()]
    if not matches:
        raise KeyError(f"No column found containing: '{fragment}'")
    return matches[0]


def map_likert(df, fragments):
    result = pd.DataFrame(index=df.index)
    for key, frag in fragments.items():
        result[key] = df[find_col(df, frag)].map(LIKERT_MAP)
    return result


def counts_vector(series):
    """Return [n_SD, n_D, n_N, n_A, n_SA] counts for a 1–5 integer series."""
    return [int((series == v).sum()) for v in (1, 2, 3, 4, 5)]


def draw_diverging(rows, title, outfile, group_gap_after=None):
    """
    rows: list of (label, counts[5]) top-to-bottom.
    Diverging stacked bars centred at the middle of the Neutral segment:
    the zero line splits Neutral in half, negatives (SD, D) extend left,
    positives (A, SA) extend right. Counts are labelled on each segment.
    group_gap_after: set of row indices after which to insert a visual gap.
    """
    group_gap_after = group_gap_after or set()
    n = len(rows)
    # y positions (top row highest), with extra spacing where groups break.
    y, ypos, gap = [], 0.0, 0.9
    for i in range(n):
        y.append(ypos)
        ypos += 1.0 + (0.6 if i in group_gap_after else 0.0)
    y = [max(y) - v for v in y]  # flip so first row is on top

    fig_h = 0.46 * ypos + 1.6
    fig, ax = plt.subplots(figsize=(11, fig_h))

    max_left = max_right = 0.0
    for (label, c), yy in zip(rows, y):
        left_start = -(c[0] + c[1] + c[2] / 2.0)   # midpoint of Neutral at x=0
        max_left = min(max_left, left_start)
        x = left_start
        for idx, cnt in enumerate(c):
            if cnt > 0:
                ax.barh(yy, cnt, left=x, height=0.72,
                        color=COLORS[idx], edgecolor="white", linewidth=0.7)
                ax.text(x + cnt / 2.0, yy, str(cnt), ha="center", va="center",
                        color="white", fontsize=9, fontweight="bold")
            x += cnt
        max_right = max(max_right, x)

    ax.axvline(0, color="#444444", linewidth=1.0, linestyle="--", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    pad = 1.0
    ax.set_xlim(max_left - pad, max_right + pad)
    # x ticks as absolute participant counts
    xt = np.arange(np.floor(max_left), np.ceil(max_right) + 1, 3)
    ax.set_xticks(xt)
    ax.set_xticklabels([str(int(abs(t))) for t in xt], fontsize=9)
    ax.set_xlabel("Number of participants  (← disagree   |   agree →)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=34)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [Patch(facecolor=COLORS[i], label=LEVELS[i]) for i in range(5)]
    ax.legend(handles=handles, ncol=5, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9,
              handlelength=1.2, columnspacing=1.4)

    fig.tight_layout()
    fig.savefig(f"{outfile}.pdf", bbox_inches="tight")
    fig.savefig(f"{outfile}.png", dpi=PNG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {outfile}.pdf / .png")


def draw_mean_bars(name, comp_a, comp_b, outfile):
    """
    Simple two-bar comparison of composite means for one construct:
    Condition A vs Condition B, with standard-error error bars and the
    mean value labelled above each bar. y-axis fixed to the 1–5 Likert scale.
    """
    means = [comp_a.mean(), comp_b.mean()]
    sems = [comp_a.std(ddof=1) / np.sqrt(len(comp_a)),
            comp_b.std(ddof=1) / np.sqrt(len(comp_b))]
    labels = ["Cond. A\ndashboard only", "Cond. B\ndashboard + AI"]
    bar_colors = ["#9E9E9E", CONSTRUCT_BAR_COLORS[name]]

    fig, ax = plt.subplots(figsize=(4.2, 4.6))
    x = np.arange(2)
    ax.bar(x, means, width=0.6, color=bar_colors, edgecolor="white",
           linewidth=0.8, yerr=sems, capsize=6,
           error_kw=dict(ecolor="#444444", elinewidth=1.2))

    for xi, m in zip(x, means):
        ax.text(xi, m + 0.08, f"{m:.2f}", ha="center", va="bottom",
                fontsize=11, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(1, 5)
    ax.set_yticks(range(1, 6))
    ax.set_ylabel("Mean composite score (1–5)", fontsize=10)
    ax.set_title(f"(n = {len(comp_a)})", fontsize=12, fontweight="bold")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.yaxis.grid(True, linewidth=0.5, color="#DDDDDD", zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(f"{outfile}.pdf", bbox_inches="tight")
    fig.savefig(f"{outfile}.png", dpi=PNG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {outfile}.pdf / .png")


def main():
    e1 = pd.read_csv("MetricMind Evaluation - 1.csv", sep=";", encoding="latin-1")
    e2 = pd.read_csv("MetricMind Evaluation - 2.csv", sep=";", encoding="latin-1")
    a = map_likert(e1, EVAL1_Q_FRAGMENTS)   # Condition A
    b = map_likert(e2, EVAL1_Q_FRAGMENTS)   # Condition B

    # ── Construct composites (rounded to nearest scale point) ────────────────
    def round_half_up(s):
        return np.floor(s + 0.5).astype(int)

    rows2, gaps2 = [], set()
    for name, items in CONSTRUCTS.items():
        comp_a = round_half_up(a[items].mean(axis=1))
        comp_b = round_half_up(b[items].mean(axis=1))
        rows2.append((f"{name}\nCond. A — dashboard only", counts_vector(comp_a)))
        rows2.append((f"{name}\nCond. B — dashboard + AI", counts_vector(comp_b)))
        gaps2.add(len(rows2) - 1)
    draw_diverging(
        rows2,
        "Construct composite scores by condition (n = 18)",
        "likert_constructs", group_gap_after=gaps2)

    # ── Per-construct grouped mean bar charts ────────────────────────────────
    # One simple figure per construct: Condition A vs Condition B composite
    # means (per-participant item average), with standard-error bars.
    for name, items in CONSTRUCTS.items():
        comp_a = a[items].mean(axis=1).dropna()
        comp_b = b[items].mean(axis=1).dropna()
        draw_mean_bars(name, comp_a, comp_b, CONSTRUCT_OUTFILES[name])

    # ── Console echo of the underlying counts for verification ───────────────
    print("\nItem counts [SD, D, N, A, SA]:")
    for q in ITEM_ORDER:
        print(f"  {q:>3}  A {counts_vector(a[q].dropna())}   "
              f"B {counts_vector(b[q].dropna())}")


if __name__ == "__main__":
    main()
