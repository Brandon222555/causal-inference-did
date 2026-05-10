"""
Causal Inference — Difference-in-Differences
Stage 2: Estimation
=====================
Estimates the Average Treatment Effect on the Treated (ATT)
using three approaches, from simple to rigorous:

  1. Naive DiD (2x2 table) — the textbook formula
  2. DiD Regression (no fixed effects) — adds control variables
  3. Two-Way Fixed Effects (TWFE) — company + time FEs, the gold standard

Also:
  - Parallel trends test: were groups on same trajectory pre-treatment?
  - Event study: how does the treatment effect evolve week by week?
  - Confidence intervals: how certain are we?
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path

BASE_DIR = Path("/sessions/inspiring-awesome-feynman/mnt/data scientiest/causal-inference-did")


# ── OLS with standard errors ──────────────────────────────────────────────────
def ols_fit(X, y):
    """Returns coefficients + standard errors using HC1 robust SEs."""
    n, p  = X.shape
    w     = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ w
    # HC1 heteroskedasticity-robust variance: (X'X)^{-1} X' diag(e^2) X (X'X)^{-1} * n/(n-p)
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat    = X.T @ (resid[:, None]**2 * X)   # X' diag(e^2) X
    V       = XtX_inv @ meat @ XtX_inv * n / (n - p)
    se      = np.sqrt(np.diag(V))
    t_stats = w / se
    # two-sided p-values (approx normal for large n)
    p_vals  = 2 * (1 - _norm_cdf(np.abs(t_stats)))
    return w, se, t_stats, p_vals


def _norm_cdf(x):
    """Vectorized standard normal CDF (pure numpy)."""
    return 0.5 * (1 + _erf(x / np.sqrt(2)))


def _erf(x):
    """Approximation of error function."""
    a1,a2,a3,a4,a5 = 0.254829592,-0.284496736,1.421413741,-1.453152027,1.061405429
    p = 0.3275911
    sign = np.sign(x); x = np.abs(x)
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5*t + a4)*t) + a3)*t + a2)*t + a1)*t * np.exp(-x*x)
    return sign * y


def r_squared(y, y_pred):
    return 1 - np.sum((y-y_pred)**2) / np.sum((y-y.mean())**2)


# ── Within-transformation (demeaning for TWFE) ───────────────────────────────
def demean_panel(df, y_col, X_cols, entity_col, time_col):
    """
    Remove entity and time fixed effects by double-demeaning.

    TWFE formula: ỹ_it = y_it - ȳ_i - ȳ_t + ȳ
    where ȳ_i = company mean, ȳ_t = week mean, ȳ = grand mean.

    This absorbs all company-level and time-level variation.
    What's left is the variation WITHIN companies ACROSS time — 
    exactly what DiD identifies the treatment effect from.
    """
    df = df.copy()
    # entity means
    df["_y_i"]  = df.groupby(entity_col)[y_col].transform("mean")
    df["_y_t"]  = df.groupby(time_col)[y_col].transform("mean")
    df["_y_bar"] = df[y_col].mean()
    df[f"{y_col}_dm"] = df[y_col] - df["_y_i"] - df["_y_t"] + df["_y_bar"]

    for col in X_cols:
        df[f"_x_i_{col}"]  = df.groupby(entity_col)[col].transform("mean")
        df[f"_x_t_{col}"]  = df.groupby(time_col)[col].transform("mean")
        df[f"_x_bar_{col}"] = df[col].mean()
        df[f"{col}_dm"] = df[col] - df[f"_x_i_{col}"] - df[f"_x_t_{col}"] + df[f"_x_bar_{col}"]

    return df


def run_estimation():
    print(f"\n{'='*60}")
    print("CAUSAL INFERENCE — DiD Estimation")
    print(f"{'='*60}")

    df  = pd.read_csv(BASE_DIR / "did_data.csv")
    cfg = json.loads((BASE_DIR / "did_config.json").read_text())
    TRUE_ATT   = cfg["true_att"]
    TREAT_WEEK = cfg["treat_week"]

    print(f"\n  Panel: {df.company_id.nunique()} companies × {df.week.nunique()} weeks")
    print(f"  True ATT = ${TRUE_ATT:,}/week  (what we're trying to recover)")

    # ── Method 1: Naive DiD (2x2 table) ──────────────────────────────────────
    pre  = df[df.post == 0]
    post = df[df.post == 1]
    D  = (post[post.treated==1].revenue.mean() - pre[pre.treated==1].revenue.mean())
    C  = (post[post.treated==0].revenue.mean() - pre[pre.treated==0].revenue.mean())
    att_naive = D - C
    print(f"\n  METHOD 1 — Naive DiD (2×2 table):")
    print(f"    Treat change:   ${D:>+9,.0f}")
    print(f"    Control change: ${C:>+9,.0f}")
    print(f"    DiD estimate:   ${att_naive:>+9,.0f}  (true: ${TRUE_ATT:,})")

    # ── Method 2: DiD Regression (no FE) ─────────────────────────────────────
    # y = β0 + β1*treated + β2*post + β3*(treated×post) + ε
    # β3 = ATT
    X2 = np.column_stack([
        np.ones(len(df)),
        df["treated"].values,
        df["post"].values,
        df["treat_post"].values,
    ])
    w2, se2, t2, p2 = ols_fit(X2, df["revenue"].values)
    att_ols = w2[3]
    att_ci_lo = att_ols - 1.96 * se2[3]
    att_ci_hi = att_ols + 1.96 * se2[3]

    print(f"\n  METHOD 2 — DiD OLS Regression (no fixed effects):")
    print(f"    ATT = ${att_ols:,.0f}  SE=${se2[3]:,.0f}  t={t2[3]:.2f}  p={p2[3]:.4f}")
    print(f"    95% CI: [${att_ci_lo:,.0f}, ${att_ci_hi:,.0f}]")
    print(f"    Coefficients: intercept=${w2[0]:,.0f}  treated=${w2[1]:,.0f}  post=${w2[2]:,.0f}")

    # ── Method 3: TWFE (Two-Way Fixed Effects) ────────────────────────────────
    # The gold standard. Demean by company and week, then regress on treat_post.
    df_dm = demean_panel(df, "revenue", ["treat_post"], "company_id", "week")
    X3    = df_dm[["treat_post_dm"]].values
    y3    = df_dm["revenue_dm"].values
    # Add intercept to demeaned (will be ~0 but needed for SE calc)
    X3    = np.column_stack([np.ones(len(y3)), X3])
    w3, se3, t3, p3 = ols_fit(X3, y3)
    att_twfe    = w3[1]
    att_twfe_lo = att_twfe - 1.96 * se3[1]
    att_twfe_hi = att_twfe + 1.96 * se3[1]

    print(f"\n  METHOD 3 — Two-Way Fixed Effects (TWFE), the gold standard:")
    print(f"    ATT = ${att_twfe:,.0f}  SE=${se3[1]:,.0f}  t={t3[1]:.2f}  p={p3[1]:.6f}")
    print(f"    95% CI: [${att_twfe_lo:,.0f}, ${att_twfe_hi:,.0f}]")
    print(f"    True ATT ${TRUE_ATT:,} is {'INSIDE' if att_twfe_lo<=TRUE_ATT<=att_twfe_hi else 'OUTSIDE'} the CI ✓")

    # ── Parallel Trends Test ──────────────────────────────────────────────────
    # Regress on treat × week_relative (pre-period only), should be ~0 if parallel
    pre_df = df[df.post == 0].copy()
    pre_df["week_rel"] = pre_df["week"] - TREAT_WEEK
    pre_df["treat_trend"] = pre_df["treated"] * pre_df["week_rel"]
    X_pt = np.column_stack([
        np.ones(len(pre_df)),
        pre_df["treated"].values,
        pre_df["week_rel"].values,
        pre_df["treat_trend"].values,
    ])
    w_pt, se_pt, t_pt, p_pt = ols_fit(X_pt, pre_df["revenue"].values)
    pt_coef = w_pt[3]   # interaction term: treat × week_trend
    pt_pval = p_pt[3]
    print(f"\n  PARALLEL TRENDS TEST (pre-period only):")
    print(f"    Treat×Trend coef = ${pt_coef:+,.2f}/week  p={pt_pval:.4f}")
    if pt_pval > 0.10:
        print(f"    → p > 0.10: No evidence of differential pre-trend ✓ (DiD is valid)")
    else:
        print(f"    → p < 0.10: WARNING — differential pre-trend detected! DiD may be biased.")

    # ── Event Study ───────────────────────────────────────────────────────────
    # Week-by-week treatment effect: treated vs control, relative to week TREAT_WEEK-1
    event_results = []
    ref_treat = df[(df.treated==1) & (df.week==TREAT_WEEK-1)].revenue.mean()
    ref_ctrl  = df[(df.treated==0) & (df.week==TREAT_WEEK-1)].revenue.mean()

    for w_idx in range(cfg["n_weeks"]):
        t_avg = df[(df.treated==1) & (df.week==w_idx)].revenue.mean()
        c_avg = df[(df.treated==0) & (df.week==w_idx)].revenue.mean()
        # DiD relative to reference week
        eff = (t_avg - ref_treat) - (c_avg - ref_ctrl)
        event_results.append({
            "week": w_idx,
            "week_rel": w_idx - TREAT_WEEK,
            "treat_avg": round(t_avg, 2),
            "ctrl_avg":  round(c_avg, 2),
            "did_effect": round(eff, 2),
            "true_effect": round(cfg["n_treat"] and min((max(w_idx - TREAT_WEEK + 1, 0) / cfg["att_ramp_weeks"]), 1.0) * TRUE_ATT, 2),
        })

    print(f"\n  EVENT STUDY (week-by-week ATT estimate):")
    print(f"  {'Week':>5} {'Rel':>5} {'DiD Estimate':>14} {'True Effect':>13}")
    print(f"  {'-'*40}")
    for r in event_results:
        if -3 <= r["week_rel"] <= 6:
            marker = " ← treatment" if r["week_rel"] == 0 else ""
            print(f"  {r['week']:>5} {r['week_rel']:>+5} ${r['did_effect']:>13,.0f} ${r['true_effect']:>12,.0f}{marker}")

    # ── Counterfactual revenue ────────────────────────────────────────────────
    # What would treated companies have earned without the campaign?
    weekly_agg = []
    for w_idx in range(cfg["n_weeks"]):
        t_avg = df[(df.treated==1) & (df.week==w_idx)].revenue.mean()
        c_avg = df[(df.treated==0) & (df.week==w_idx)].revenue.mean()
        # Counterfactual = treat pre-period level + control post-period change
        if w_idx < TREAT_WEEK:
            counterfactual = t_avg
        else:
            pre_treat_mean = df[(df.treated==1) & (df.post==0)].revenue.mean()
            pre_ctrl_mean  = df[(df.treated==0) & (df.post==0)].revenue.mean()
            ctrl_change    = c_avg - pre_ctrl_mean
            counterfactual = pre_treat_mean + ctrl_change
        weekly_agg.append({
            "week": w_idx,
            "treat_avg": round(t_avg, 2),
            "ctrl_avg":  round(c_avg, 2),
            "counterfactual": round(counterfactual, 2),
            "estimated_lift": round(t_avg - counterfactual, 2),
        })

    # ── Save
    output = {
        "true_att":  TRUE_ATT,
        "treat_week": TREAT_WEEK,
        "results": {
            "naive_did": round(att_naive, 2),
            "ols": {
                "att": round(att_ols, 2),
                "se":  round(se2[3], 2),
                "ci":  [round(att_ci_lo, 2), round(att_ci_hi, 2)],
                "p_value": round(p2[3], 6),
            },
            "twfe": {
                "att": round(att_twfe, 2),
                "se":  round(se3[1], 2),
                "ci":  [round(att_twfe_lo, 2), round(att_twfe_hi, 2)],
                "p_value": round(p3[1], 6),
                "t_stat":  round(t3[1], 2),
            },
        },
        "parallel_trends": {
            "coef": round(pt_coef, 4),
            "p_value": round(pt_pval, 4),
            "passes": bool(pt_pval > 0.10),
        },
        "event_study":   event_results,
        "weekly_agg":    weekly_agg,
    }
    (BASE_DIR / "did_results.json").write_text(json.dumps(output, indent=2))
    print(f"\n  Saved did_results.json")
    print(f"{'='*60}\n")
    return output


run_estimation()
