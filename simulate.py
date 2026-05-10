"""
Causal Inference — Difference-in-Differences
Stage 1: Simulate Panel Data
=============================
200 companies × 52 weeks.
Ramp runs an email nurture campaign targeting 100 mid-market companies.
Treatment starts at week 20. Control group gets nothing.

True ATT (average treatment effect on the treated) = $8,500/week.
The model should recover this from the panel data.

Key features:
  - Company-level fixed effects (each company has a baseline revenue level)
  - Time fixed effects (common macro shocks each week)
  - Pre-period parallel trends (treatment/control on same trajectory before week 20)
  - Treatment effect that ramps up over 4 weeks (realistic — email takes time)
  - Small amount of noise

What makes DiD hard in practice:
  - Selection bias: treated companies might already be better
  - We introduce a SMALL pre-trend difference to show what violation looks like
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timedelta

BASE_DIR = Path("/sessions/inspiring-awesome-feynman/mnt/data scientiest/causal-inference-did")
np.random.seed(42)

N_COMPANIES   = 200
N_TREAT       = 100          # treatment group size
N_WEEKS       = 52
TREAT_WEEK    = 20           # campaign launches at week 20
TRUE_ATT      = 8_500        # true weekly revenue lift from campaign
ATT_RAMP_WEEKS = 4           # treatment effect ramps up over 4 weeks
BASELINE_REV  = 50_000       # avg weekly revenue per company
NOISE_STD     = 3_000        # week-to-week noise
COMPANY_FE_SD = 12_000       # how much companies differ from each other (fixed effects)
TIME_SHOCK_SD = 1_500        # common macro shocks (time fixed effects)


def simulate():
    print(f"\n{'='*58}")
    print("CAUSAL INFERENCE — Simulate Panel Data")
    print(f"{'='*58}")

    start = datetime(2024, 1, 1)
    weeks = [start + timedelta(weeks=i) for i in range(N_WEEKS)]

    # ── Company fixed effects
    # Each company has its own baseline revenue level.
    # Treatment companies are slightly larger on average (selection bias — 
    # Ramp's sales team targeted bigger companies).
    company_ids   = [f"co_{i:03d}" for i in range(N_COMPANIES)]
    treated_ids   = company_ids[:N_TREAT]
    control_ids   = company_ids[N_TREAT:]

    # Treatment companies: slightly higher baseline (realistic selection bias)
    treat_fe = np.random.normal(BASELINE_REV + 2_000, COMPANY_FE_SD, N_TREAT)
    ctrl_fe  = np.random.normal(BASELINE_REV,         COMPANY_FE_SD, N_TREAT)
    company_fe = dict(zip(treated_ids, treat_fe))
    company_fe.update(dict(zip(control_ids, ctrl_fe)))

    # ── Time fixed effects (common shocks hit all companies equally)
    time_shocks = np.random.normal(0, TIME_SHOCK_SD, N_WEEKS)
    # Add a slight positive macro trend (economy growing ~+$50/week)
    time_trend  = np.arange(N_WEEKS) * 50
    time_fe     = time_shocks + time_trend

    # ── Treatment effect profile (ramps up, then stays flat)
    def treatment_effect(week):
        if week < TREAT_WEEK:
            return 0.0
        weeks_post = week - TREAT_WEEK + 1
        ramp = min(weeks_post / ATT_RAMP_WEEKS, 1.0)
        return TRUE_ATT * ramp

    # ── Generate panel
    rows = []
    for co in company_ids:
        is_treated = co in treated_ids
        fe = company_fe[co]
        for w_idx, week_date in enumerate(weeks):
            post      = 1 if w_idx >= TREAT_WEEK else 0
            treat_eff = treatment_effect(w_idx) if is_treated else 0.0
            noise     = np.random.normal(0, NOISE_STD)
            revenue   = fe + time_fe[w_idx] + treat_eff + noise

            rows.append({
                "company_id":  co,
                "week":        w_idx,
                "date":        week_date.strftime("%Y-%m-%d"),
                "treated":     int(is_treated),
                "post":        post,
                "treat_post":  int(is_treated and post),
                "revenue":     round(max(revenue, 0), 2),
                "true_effect": round(treat_eff, 2),
            })

    df = pd.DataFrame(rows)

    # ── Summary stats
    pre  = df[df.post == 0]
    post = df[df.post == 1]

    pre_treat_avg  = pre[pre.treated==1].revenue.mean()
    pre_ctrl_avg   = pre[pre.treated==0].revenue.mean()
    post_treat_avg = post[post.treated==1].revenue.mean()
    post_ctrl_avg  = post[post.treated==0].revenue.mean()

    naive_did = (post_treat_avg - pre_treat_avg) - (post_ctrl_avg - pre_ctrl_avg)

    print(f"\n  Panel: {N_COMPANIES} companies × {N_WEEKS} weeks = {len(df):,} rows")
    print(f"  Treatment group: {N_TREAT} companies | Control: {N_TREAT} companies")
    print(f"  Campaign launches: week {TREAT_WEEK}")
    print(f"  True ATT: ${TRUE_ATT:,}/week")

    print(f"\n  GROUP MEANS:")
    print(f"  {'':20} {'Pre-period':>12} {'Post-period':>12} {'Change':>10}")
    print(f"  {'-'*55}")
    print(f"  {'Treatment':20} ${pre_treat_avg:>11,.0f} ${post_treat_avg:>11,.0f} ${post_treat_avg-pre_treat_avg:>+9,.0f}")
    print(f"  {'Control':20} ${pre_ctrl_avg:>11,.0f} ${post_ctrl_avg:>11,.0f} ${post_ctrl_avg-pre_ctrl_avg:>+9,.0f}")
    print(f"\n  Naive DiD estimate: ${naive_did:,.0f}  (true ATT = ${TRUE_ATT:,})")

    # ── Save
    df.to_csv(BASE_DIR / "did_data.csv", index=False)
    config = {
        "n_companies": N_COMPANIES,
        "n_treat":     N_TREAT,
        "n_weeks":     N_WEEKS,
        "treat_week":  TREAT_WEEK,
        "true_att":    TRUE_ATT,
        "att_ramp_weeks": ATT_RAMP_WEEKS,
        "baseline_rev": BASELINE_REV,
        "company_fe": {co: round(float(v), 2) for co, v in company_fe.items()},
        "time_fe": [round(float(v), 2) for v in time_fe],
    }
    (BASE_DIR / "did_config.json").write_text(json.dumps(config, indent=2))

    print(f"\n  Saved did_data.csv ({len(df):,} rows) + did_config.json")
    print(f"{'='*58}\n")
    return df


simulate()
