"""
MetricMind Evaluation — Statistical Analysis Script
=====================================================
Replicates the quantitative analysis for the within-subjects
AB/BA counterbalanced vignette study comparing Condition A
(dashboard only) vs Condition B (dashboard + AI reasoning).

Requirements:
    pip install pandas scipy numpy

Usage:
    Place the two Microsoft Forms exports in the same directory,
    then run:  python analysis.py

Input files (semicolon-delimited, ISO-8859-1 encoded):
    MetricMind Evaluation - 1.csv — post-Condition A Likert responses (Q1–Q11)
    MetricMind Evaluation - 2.csv — post-Condition B Likert responses (Q1–Q11)
                plus trust/usefulness items (Q12–Q15)
                plus open-ended responses (not analysed here)

Participant ID convention:
    A01–A09 = Order AB (saw dashboard only first)
    B01–B09 = Order BA (saw dashboard + AI first)

The form number is fixed to the condition, not the period:
    eval1 always captures Condition A scores
    eval2 always captures Condition B scores + trust items
"""

import pandas as pd
import numpy as np
from scipy import stats

# ── CONFIGURATION ────────────────────────────────────────────────────────────

LIKERT_MAP = {
    "Strongly Disagree": 1,
    "Disagree": 2,
    "Neutral": 3,
    "Agree": 4,
    "Strongly Agree": 5,
}

# Column name fragments from Microsoft Forms export.
# Adjust these if your column headers differ.
ID_COL = "Please enter Participant ID provided to you by the researcher"

# Eval1 Likert column fragments (Q5–Q7 = Cognitive Load, Q1–Q4 = Perceived
# Understanding, Q8–Q11 = Sustainability Awareness)
EVAL1_Q_FRAGMENTS = {
    "Q5":  "I could interpret the data without significant mental effort",
    "Q6":  "Processing the information presented required little mental effort",
    "Q7":  "I could work through the information without feeling overloaded",
    "Q1":  "I understood the current state of the team",
    "Q2":  "I could identify what the most pressing concern was",
    "Q3":  "I understood what the key metrics were telling me",
    "Q4":  "I had a clear picture of the team",
    "Q8":  "I considered the impact of my decision on team wellbeing",
    "Q9":  "The information shown on the interface made it easy to factor team wellbeing",
    "Q10": "I considered the impact of my decision on the technical health",
    "Q11": "The interface made it easy to factor the technical health",
}

# Eval2 adds trust items Q12–Q15
EVAL2_EXTRA_FRAGMENTS = {
    "Q12": "The AI-generated explanation helped me understand the data better",
    "Q13": "I would trust this system",
    "Q14": "The recommendations provided were relevant",
    "Q15": "The recommendations provided were actionable",
}

CONSTRUCTS = {
    "Cognitive Load":          ["Q5", "Q6", "Q7"],
    "Perceived Understanding": ["Q1", "Q2", "Q3", "Q4"],
    "Sustainability Awareness":["Q8", "Q9", "Q10", "Q11"],
    "Individual Sustainability":["Q8", "Q9"],
    "Technical Sustainability": ["Q10", "Q11"],
}

TRUST_ITEMS = ["Q12", "Q13", "Q14", "Q15"]
ALPHA = 0.05

# ── HELPERS ──────────────────────────────────────────────────────────────────

def find_col(df, fragment):
    """Return the first column whose name contains the given fragment."""
    matches = [c for c in df.columns if fragment.lower() in c.lower()]
    if not matches:
        raise KeyError(f"No column found containing: '{fragment}'")
    return matches[0]


def map_likert(df, fragments):
    """
    For each {key: fragment} pair, find the matching column and recode
    text responses to integers 1–5. Returns a new DataFrame with keys
    as column names.
    """
    result = pd.DataFrame(index=df.index)
    for key, frag in fragments.items():
        col = find_col(df, frag)
        result[key] = df[col].map(LIKERT_MAP)
    return result


def composite(df, items):
    """Row-wise mean of specified items."""
    return df[items].mean(axis=1)


def shapiro_test(diffs):
    """Shapiro-Wilk on paired differences. Returns (W, p)."""
    stat, p = stats.shapiro(diffs)
    return stat, p


def run_paired_test(a_scores, b_scores):
    """
    1. Compute paired differences (B - A).
    2. Test normality with Shapiro-Wilk.
    3. Apply paired t-test if normal, Wilcoxon otherwise.
    4. Compute Cohen's d (t-test) or Rosenthal's r (Wilcoxon).
    Returns a dict with all relevant statistics.
    """
    diffs = b_scores - a_scores
    n = len(diffs)

    sw_stat, sw_p = shapiro_test(diffs.dropna())
    normal = sw_p > ALPHA

    result = {
        "n": n,
        "cond_a_median": a_scores.median(),
        "cond_a_q1": a_scores.quantile(0.25),
        "cond_a_q3": a_scores.quantile(0.75),
        "cond_b_median": b_scores.median(),
        "cond_b_q1": b_scores.quantile(0.25),
        "cond_b_q3": b_scores.quantile(0.75),
        "sw_stat": sw_stat,
        "sw_p": sw_p,
        "normal": normal,
    }

    if normal:
        t_stat, p_val = stats.ttest_rel(b_scores, a_scores)
        mean_diff = diffs.mean()
        sd_diff = diffs.std(ddof=1)
        cohens_d = mean_diff / sd_diff if sd_diff != 0 else 0.0
        result.update({
            "test": "Paired t-test",
            "statistic": t_stat,
            "df": n - 1,
            "p_value": p_val,
            "effect_size_label": "Cohen's d",
            "effect_size": cohens_d,
        })
    else:
        # Normal-approximation Wilcoxon. method="approx" makes SciPy return the
        # z-statistic directly (res.zstatistic), so the effect size is built from
        # the test's actual standardised statistic. The old code instead
        # back-derived z from the p-value via stats.norm.ppf(p/2) * sign(w_stat),
        # which was wrong on two counts: (a) it assumes a normal approximation
        # even when SciPy computed an exact p-value, so z and p could disagree;
        # and (b) the Wilcoxon W statistic is always >= 0, so np.sign(w_stat) was
        # always +1 and carried no sign information. With ties/zeros present
        # (always the case for these 2-item Likert composites) SciPy's "auto"
        # method already uses this same normal approximation, so the p-value is
        # unchanged — we are only fixing how z, and therefore r, is obtained.
        res = stats.wilcoxon(b_scores, a_scores, zero_method="wilcox",
                             method="approx", correction=False)
        w_stat, p_val, z = res.statistic, res.pvalue, res.zstatistic
        # Rosenthal's effect-size r = |Z| / sqrt(N), with N = number of paired
        # observations (n). Source: Rosenthal (1991), "Meta-Analytic Procedures
        # for Social Research"; applied to the Wilcoxon signed-rank test by
        # Tomczak & Tomczak (2014), Trends in Sport Sciences 1(21):19-25, and
        # Pallant, "SPSS Survival Manual". (Some authors — e.g. Field, 2009 —
        # divide by sqrt(2n); we use N = n, the number of difference scores the
        # statistic is computed over.)
        rosenthal_r = abs(z) / np.sqrt(n)
        result.update({
            "test": "Wilcoxon signed-rank",
            "statistic": w_stat,
            "df": None,
            "p_value": p_val,
            "z": z,
            "effect_size_label": "Rosenthal's r",
            "effect_size": rosenthal_r,
        })

    result["significant"] = result["p_value"] < ALPHA
    return result


def sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def print_result(name, r):
    df_str = f"({r['df']})" if r["df"] is not None else ""
    print(f"\n{'─'*60}")
    print(f"  {name}")
    print(f"{'─'*60}")
    print(f"  n = {r['n']}")
    print(f"  Cond. A  Mdn = {r['cond_a_median']:.2f}  "
          f"IQR [{r['cond_a_q1']:.2f}–{r['cond_a_q3']:.2f}]")
    print(f"  Cond. B  Mdn = {r['cond_b_median']:.2f}  "
          f"IQR [{r['cond_b_q1']:.2f}–{r['cond_b_q3']:.2f}]")
    print(f"  Shapiro-Wilk: W = {r['sw_stat']:.4f}, p = {r['sw_p']:.4f}  "
          f"→ {'Normal ✓' if r['normal'] else 'Non-normal'}")
    print(f"  Test: {r['test']}")
    stat_label = f"t{df_str}" if r['normal'] else "W"
    print(f"  {stat_label} = {r['statistic']:.3f}, "
          f"p = {r['p_value']:.4f} {sig_stars(r['p_value'])}")
    if not r["normal"] and r.get("z") is not None:
        print(f"  Z = {r['z']:.3f}")
    print(f"  {r['effect_size_label']} = {r['effect_size']:.3f}")
    print(f"  Significant at α={ALPHA}: {r['significant']}")


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    # ── Load data ────────────────────────────────────────────────────────────
    print("Loading data...")
    # Microsoft Forms exports are semicolon-delimited and ISO-8859-1 encoded
    # (the Sustainability Awareness headers carry a leading \xa0 non-breaking space).
    e1 = pd.read_csv("MetricMind Evaluation - 1.csv", sep=";", encoding="latin-1")
    e2 = pd.read_csv("MetricMind Evaluation - 2.csv", sep=";", encoding="latin-1")

    # ── Recode Likert responses ───────────────────────────────────────────────
    id1 = e1[ID_COL].str.strip()
    id2 = e2[ID_COL].str.strip()

    q1  = map_likert(e1, EVAL1_Q_FRAGMENTS)
    q1[ID_COL] = id1.values

    # Concatenate (not .update) so the extra trust items Q12–Q15 are actually
    # ADDED as new columns — DataFrame.update only overwrites existing columns.
    q2  = pd.concat(
        [map_likert(e2, EVAL1_Q_FRAGMENTS), map_likert(e2, EVAL2_EXTRA_FRAGMENTS)],
        axis=1,
    )
    q2[ID_COL] = id2.values

    # ── Guard: every Likert cell must have mapped to 1–5 ──────────────────────
    # An unmapped response becomes NaN and would silently distort a composite.
    for label, frame in (("eval1", q1), ("eval2", q2)):
        item_cols = [c for c in frame.columns if c != ID_COL]
        n_bad = frame[item_cols].isna().sum().sum()
        if n_bad:
            bad = frame[item_cols].isna().sum()
            raise ValueError(
                f"{label}: {n_bad} Likert response(s) failed to map to 1–5 "
                f"(unrecognised or blank). Per-item NaN counts:\n{bad[bad > 0]}")

    # ── Merge on participant ID ───────────────────────────────────────────────
    # eval1 always = Condition A scores
    # eval2 always = Condition B scores (+ trust items)
    merged = pd.merge(
        q1.rename(columns={k: f"{k}_A" for k in EVAL1_Q_FRAGMENTS}),
        q2.rename(columns={k: f"{k}_B" for k in {**EVAL1_Q_FRAGMENTS, **EVAL2_EXTRA_FRAGMENTS}}),
        on=ID_COL,
        how="inner",
    )
    merged["order"] = merged[ID_COL].str[0].map({"A": "AB", "B": "BA"})

    # ── Guard: no participant silently dropped by the inner join ──────────────
    ids1, ids2 = set(id1), set(id2)
    only1, only2 = ids1 - ids2, ids2 - ids1
    if only1 or only2:
        print(f"  ⚠️  Unmatched participants dropped by join — "
              f"only in eval1: {sorted(only1)}; only in eval2: {sorted(only2)}")
    else:
        print(f"  All {len(ids1)} participants matched across both forms — none dropped.")

    n_total = len(merged)
    n_ab = (merged["order"] == "AB").sum()
    n_ba = (merged["order"] == "BA").sum()
    print(f"\nMatched participants: n={n_total} (AB={n_ab}, BA={n_ba})")

    # ── Paired construct analysis ─────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  PAIRED CONSTRUCT ANALYSIS")
    print("═"*60)

    results = {}
    for name, items in CONSTRUCTS.items():
        a_scores = composite(
            merged[[f"{i}_A" for i in items]].rename(
                columns={f"{i}_A": i for i in items}), items)
        b_scores = composite(
            merged[[f"{i}_B" for i in items]].rename(
                columns={f"{i}_B": i for i in items}), items)
        r = run_paired_test(a_scores, b_scores)
        results[name] = r
        print_result(name, r)

    # ── Trust and usefulness (descriptive, Condition B / eval2 only) ──────────
    print("\n" + "═"*60)
    print("  TRUST AND USEFULNESS — DESCRIPTIVE (Condition B, all n)")
    print("═"*60)
    for item in TRUST_ITEMS:
        col = f"{item}_B"
        scores = merged[col].dropna()
        print(f"\n  {item}  n={len(scores)}")
        print(f"    Median = {scores.median():.2f}  "
              f"IQR [{scores.quantile(0.25):.2f}–{scores.quantile(0.75):.2f}]")
        print(f"    Mean = {scores.mean():.2f}  SD = {scores.std():.2f}")

    # ── Order effect check ────────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  ORDER EFFECT CHECK")
    print("═"*60)
    print(f"  {'Construct':<28} {'AB:A':>6} {'AB:B':>6} {'BA:A':>6} "
          f"{'BA:B':>6} {'Δ AB':>6} {'Δ BA':>6} {'Flag':>5}")
    print("  " + "─"*70)

    ab = merged[merged["order"] == "AB"]
    ba = merged[merged["order"] == "BA"]

    for name, items in list(CONSTRUCTS.items())[:3]:   # top-level only
        def mdn(df, suffix):
            cols = [f"{i}_{suffix}" for i in items]
            return df[cols].mean(axis=1).median()

        ab_a = mdn(ab, "A"); ab_b = mdn(ab, "B")
        ba_a = mdn(ba, "A"); ba_b = mdn(ba, "B")
        d_ab = ab_b - ab_a
        d_ba = ba_b - ba_a
        flag = "⚠️" if abs(d_ab - d_ba) > 0.5 else "✓"
        print(f"  {name:<28} {ab_a:>6.2f} {ab_b:>6.2f} {ba_a:>6.2f} "
              f"{ba_b:>6.2f} {d_ab:>+6.2f} {d_ba:>+6.2f} {flag:>5}")

    # ── Export summary CSV ────────────────────────────────────────────────────
    rows = []
    for name, r in results.items():
        rows.append({
            "Construct": name,
            "Cond_A_Mdn": round(r["cond_a_median"], 2),
            "Cond_A_IQR": f"{r['cond_a_q1']:.2f}–{r['cond_a_q3']:.2f}",
            "Cond_B_Mdn": round(r["cond_b_median"], 2),
            "Cond_B_IQR": f"{r['cond_b_q1']:.2f}–{r['cond_b_q3']:.2f}",
            "SW_W": round(r["sw_stat"], 4),
            "SW_p": round(r["sw_p"], 4),
            "Normal": r["normal"],
            "Test": r["test"],
            "Statistic": round(r["statistic"], 3),
            "Z": round(r["z"], 3) if r.get("z") is not None else "",
            "p_value": round(r["p_value"], 4),
            "Effect_size_label": r["effect_size_label"],
            "Effect_size": round(r["effect_size"], 3),
            "Significant": r["significant"],
            "Stars": sig_stars(r["p_value"]),
        })
    out = pd.DataFrame(rows)
    out.to_csv("metricmind_results.csv", index=False)
    print("\n\nResults exported to metricmind_results.csv")


if __name__ == "__main__":
    main()