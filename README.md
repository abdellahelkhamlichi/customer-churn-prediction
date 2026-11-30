# Customer Churn Prediction — from probability to a retention decision

A churn model is easy. A churn model whose probabilities you can put a budget
behind is not. This project does the second one, and shows the arithmetic that
turns a score into a call list.

![cover](outputs/cover_churn.png)

**Data:** IBM Telco Customer Churn, a public sample of 7,043 subscribers
(26.5% churned). This is a public dataset, not client work. No client data was
used and no commercial result is claimed.

---

## Key results

All figures below come from a 1,409-customer test split that neither the model
nor the calibrator ever saw.

| Model | ROC-AUC | PR-AUC | Brier | Predicted / actual churn |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.8324 | 0.6221 | 0.1415 | 1.016 |
| **XGBoost (tuned)** | **0.8374** | **0.6456** | **0.1388** | **1.008** |
| XGBoost + isotonic calibration | 0.8303 | 0.5869 | 0.1425 | 0.959 |

Hyper-parameters were chosen by 5-fold randomised search on the training split
only, scored on PR-AUC, because with a 26% base rate PR-AUC is the honest
metric and accuracy is not.

**Boosting bought about 4% of PR-AUC over logistic regression.** On this data
that is worth having, but it is not the order of magnitude people expect, and
the tuned model turned out to be a very shallow one (depth 2, heavy
regularisation). A client who wants a model their own analysts can read should
be told that logistic regression gets them most of the way.

**Calibration was tested and then not applied.** The calibration split was cut
in half: one half fitted the isotonic map, the other half judged it. Held-out
Brier was 0.1234 raw against 0.1241 isotonic, so the raw probabilities were
kept. They were already close to right — predicted churn came out at 1.008x
observed. Calibration is a check you run, not a step you always apply; in my
credit-risk case study the same check found a 4.9x overestimate and the
correction was essential.

![calibration](outputs/fig_calibration.png)

---

## The part that decides the budget

A probability does not tell you who to phone. The decision needs three numbers
the business owns, not the data scientist:

| Assumption | Value used here |
|---|---|
| Contribution margin on subscription revenue | 30% |
| Revenue horizon treated as at risk | 12 months |
| Cost of one retention contact or offer | $25 |
| Share of would-be churners actually saved | 30% |

For each customer: **expected value of contacting = P(churn) × uplift ×
margin at risk − contact cost.** Contact the customer when that is positive.

| Retention policy | Contacted | Net expected profit |
|---|---|---|
| Contact everyone | 1,409 | **−$5,114** |
| Probability above 0.50 | 293 | $8,876 |
| Top 20% by probability | 282 | $8,664 |
| Best single global threshold (0.33) | 505 | $10,656 |
| **Target by expected value** | 478 | **$11,454** |

![strategies](outputs/fig_strategies.png)

Two things worth saying out loud:

- **Contacting everyone loses money.** The campaign costs more than the margin
  it rescues. That result alone is worth more to a marketing team than another
  decimal of AUC.
- **Value-based targeting beats the best possible single threshold** by about
  7%, because a threshold treats a $20/month customer and a $110/month
  customer as the same decision. They are not.

The same point in the ranking: take the first 200 customers on each list.

| First 200 contacts, ranked by | Margin at risk captured | True churners in the list |
|---|---|---|
| Churn probability | $56,650 | 133 |
| **Expected value** | **$63,792** | 134 |

Same number of real churners found, about **13% more money protected**.

![ranking](outputs/fig_ranking.png)

---

## What drives churn here

![shap](outputs/fig_shap.png)

In order of mean absolute SHAP contribution: month-to-month contract, short
tenure, high monthly charges, no online security add-on, fibre-optic internet,
and no tech support. The direction of each is in
`outputs/shap_drivers.json`.

The operational reading: the highest-risk customers are new, on a rolling
contract, paying a lot, and using none of the sticky add-ons. That is a
retention offer you can actually design — a contract incentive plus a bundled
add-on, aimed at month 1 to month 12.

---

## Limits

Stated plainly, because a model sold without its limits is a liability.

- **No time dimension.** This dataset is a snapshot with no event dates, so a
  proper out-of-time test is impossible. The split here is random and
  stratified. On client data I build the target from an observation window and
  an outcome window and test on a later period, which is the only way to catch
  leakage from features that are really consequences of churning.
- **The uplift assumption is the weak link.** The 30% save rate is an
  assumption, not a measurement. Whether a contact actually changes behaviour
  is an uplift-modelling question and needs a holdout group in a live campaign.
  Everything in the profit table scales with that number.
- **Churn is already labelled here.** On real subscription data, defining churn
  (cancellation, or inactivity over a chosen horizon) is usually the first
  week of the work and changes the whole model.
- **One dataset, one industry.** These coefficients do not transfer to another
  business.

---

## Reproduce

```bash
pip install -r requirements.txt
python churn_pipeline.py      # models, calibration check, decision layer
python shap_and_plots.py      # SHAP drivers and figures
python make_cover.py          # portfolio cover
streamlit run app.py          # interactive retention dashboard
```

Outputs land in `outputs/`: `results.json` (every number in this README),
`retention_priority_list.csv` (the ranked call list), `shap_drivers.json`,
and the figures.

---

Abdellah El Khamlichi — Finance, Actuarial Science & Data Science (MSc).
More case studies: credit risk and probability calibration, motor insurance
pricing with GLMs, portfolio risk and optimisation.
