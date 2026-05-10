# Causal Inference — Difference-in-Differences

> Email campaign incrementality test: did the campaign *cause* revenue lift, or would those companies have converted anyway?
> Built to demonstrate skills relevant to **Ramp Senior Data Scientist · Growth**.

---

## The Core Question

MMM tells you *how much* each channel contributed to revenue. But it can't answer: **would that revenue have happened anyway?**

DiD can. It uses a control group as the counterfactual — what the treated companies would have looked like without the campaign.

---

## Setup

- **200 companies** × **52 weeks** = 10,400 row panel dataset
- **Treatment group**: 100 companies receive email nurture campaign at week 20
- **Control group**: 100 similar companies, no campaign
- **True ATT**: $8,500/week per company (baked into simulation)
- **Goal**: recover the true ATT using only the observed data

---

## The Pipeline

```
simulate.py  →  model.py  →  did_dashboard.html
  (panel)     (3 methods)      (parallel trends
               + event study    + event study viz)
```

### Stage 1 — simulate.py
Generates panel data with realistic features:
- Company-level fixed effects (each company has its own baseline revenue)
- Time-level shocks (macro events hit all companies equally)
- Treatment effect ramps up over 4 weeks (email nurture isn't instant)
- Small selection bias built in (Ramp targeted slightly larger companies)

### Stage 2 — model.py
Estimates ATT using three approaches:

**Method 1 — Naive DiD (2×2 table)**
```
ATT = (Treat_post − Treat_pre) − (Ctrl_post − Ctrl_pre) = $8,171
```

**Method 2 — OLS DiD Regression**
```python
y = β₀ + β₁·treated + β₂·post + β₃·(treated×post) + ε
# β₃ = ATT = $8,171   SE=$470   p≈0
```

**Method 3 — Two-Way Fixed Effects (TWFE)** ⭐ Gold Standard
```
ỹ_it = y_it − ȳ_i − ȳ_t + ȳ   (double-demeaning)
# ATT = $8,171   SE=$121   t=67.5   p≈0
```

TWFE absorbs all company-level variation and all time-level variation. Standard error shrinks 4× vs OLS because company noise is removed.

---

## Results

| Method | ATT | SE | 95% CI | True inside CI? |
|---|---|---|---|---|
| Naive DiD | $8,171 | — | — | — |
| OLS DiD | $8,171 | $470 | [$7,250–$9,092] | ✓ |
| **TWFE** | **$8,171** | **$121** | **[$7,933–$8,408]** | **✓** |
| Ground truth | $8,500 | — | — | — |

**3.9% estimation error.** True ATT is inside the 95% CI.

---

## Parallel Trends Test

```
Treat×Trend coef = −$28.62/week   p = 0.6546
```

p > 0.10 → no evidence of differential pre-trend → **DiD is valid** ✓

This is the most important assumption check. If it fails, the control group is a bad counterfactual and the entire estimate is invalid.

---

## Event Study

Week-by-week ATT estimates show the hallmarks of a clean DiD:

```
Week −3:  $727   (near zero — no pre-trend)
Week −2:  $360   (near zero — no pre-trend)
Week  0: $3,291  (treatment starts — partial effect, week 1 of ramp)
Week +3: $9,412  (fully ramped — close to true $8,500)
Week +6: $9,326  (stable — campaign holding)
```

---

## Annual Revenue Impact

```
$8,171/week × 100 companies × 21 post-treatment weeks ≈ $17M incremental revenue
```

---

## Key Concepts Demonstrated

**Counterfactual** — the control group tells you what the treatment group *would have done* without the intervention. The difference is the causal effect.

**Parallel trends assumption** — treatment and control must be on the same trajectory pre-treatment. If Ramp always targeted fast-growing companies, this breaks.

**Selection bias** — we modeled it: treatment companies have $2K higher baseline revenue. TWFE removes this automatically because company fixed effects absorb all time-invariant differences.

**TWFE double-demeaning** — by subtracting company means and time means, we remove all variation that can't be attributed to the treatment. What's left is the within-company, within-time signal.

**What DiD can't do** — if both email and paid social ran simultaneously on the same companies, DiD can tell you the combined lift but can't split the two apart. You'd need a 3-arm experiment (email-only, social-only, both) to decompose them.

---

## Stack

```
Python 3 · numpy · pandas · pure numpy stats (no scipy)
Chart.js (dashboard) · JSON data files
```

All OLS + HC1 robust standard errors implemented from scratch using `numpy.linalg`.

---

## Run It

```bash
cd causal-inference-did
python3 simulate.py    # generates did_data.csv + did_config.json
python3 model.py       # runs DiD estimation → did_results.json
open did_dashboard.html  # parallel trends + event study + counterfactual
```

---

## Project Structure

```
causal-inference-did/
├── simulate.py          Stage 1: 200-company × 52-week panel data
├── model.py             Stage 2: Naive DiD → OLS → TWFE + event study
├── did_dashboard.html   Interactive Chart.js dashboard
├── did_data.csv         Panel dataset (10,400 rows)
├── did_config.json      Simulation parameters + ground truth
└── did_results.json     All estimation results + weekly aggregates
```

---

*Part of a portfolio targeting Ramp Senior DS · Growth ($165K–$228K)*
*See also: [marketing-mix-model](../marketing-mix-model) — the companion MMM project*
