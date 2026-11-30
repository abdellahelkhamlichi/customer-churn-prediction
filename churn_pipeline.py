"""
Customer churn prediction with calibrated probabilities and a cost-sensitive
retention decision layer.

Data: IBM Telco Customer Churn (public sample dataset, 7,043 subscribers).
Everything below is computed from that file. No client data is involved.
"""
import json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             precision_score, recall_score, f1_score)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- 1. load
df = pd.read_csv("data/telco.csv")
# TotalCharges is blank for brand-new subscribers (tenure == 0)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["y"] = (df["Churn"] == "Yes").astype(int)

TARGET, ID = "y", "customerID"
drop = [ID, "Churn", TARGET]
X = df.drop(columns=drop)
y = df[TARGET].values

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

# -------------------------------------------- 2. three-way split
# train -> fit models | calib -> fit the probability calibrator only
# test  -> never seen by either, used for every number reported
X_tr, X_tmp, y_tr, y_tmp, idx_tr, idx_tmp = train_test_split(
    X, y, df.index.values, test_size=0.40, stratify=y, random_state=SEED)
X_cal, X_te, y_cal, y_te, idx_cal, idx_te = train_test_split(
    X_tmp, y_tmp, idx_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

print(f"train {len(y_tr)} | calibration {len(y_cal)} | test {len(y_te)}")
print(f"churn rate overall {y.mean():.4f}  test {y_te.mean():.4f}")

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# -------------------------------------------- 3. baseline + challenger
logreg = Pipeline([("pre", pre),
                   ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
logreg.fit(X_tr, y_tr)

pre_x = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
xgb = Pipeline([("pre", pre_x),
                # hyper-parameters chosen by 5-fold randomised search on the
                # TRAINING split only, scored on PR-AUC (see tune.py)
                ("clf", XGBClassifier(
                    n_estimators=400, max_depth=2, learning_rate=0.02,
                    subsample=0.7, colsample_bytree=0.8,
                    reg_lambda=10, min_child_weight=10,
                    eval_metric="logloss", random_state=SEED))])
xgb.fit(X_tr, y_tr)

def probs(m, Xd):
    return m.predict_proba(Xd)[:, 1]

p_lr_te, p_xgb_te = probs(logreg, X_te), probs(xgb, X_te)
p_xgb_cal = probs(xgb, X_cal)

# -------------------------------------------- 4. calibration, and whether it helps
# The calibration split is halved: one half fits the isotonic map, the other
# half decides whether applying it is actually an improvement. The test split
# plays no part in that decision.
cal_fit_i, cal_eval_i = train_test_split(
    np.arange(len(y_cal)), test_size=0.5, stratify=y_cal, random_state=SEED)

iso = IsotonicRegression(out_of_bounds="clip").fit(
    p_xgb_cal[cal_fit_i], y_cal[cal_fit_i])

brier_raw_eval = brier_score_loss(y_cal[cal_eval_i], p_xgb_cal[cal_eval_i])
brier_iso_eval = brier_score_loss(y_cal[cal_eval_i], iso.predict(p_xgb_cal[cal_eval_i]))
use_isotonic = brier_iso_eval < brier_raw_eval
print(f"held-out Brier  raw={brier_raw_eval:.4f}  isotonic={brier_iso_eval:.4f}"
      f"  -> {'apply isotonic' if use_isotonic else 'keep raw probabilities'}")

p_cal_te = iso.predict(p_xgb_te)              # reported for comparison
p_final_te = p_cal_te if use_isotonic else p_xgb_te

def report(name, p, yt):
    return {
        "model": name,
        "roc_auc": round(float(roc_auc_score(yt, p)), 4),
        "pr_auc": round(float(average_precision_score(yt, p)), 4),
        "brier": round(float(brier_score_loss(yt, p)), 4),
        "mean_predicted": round(float(p.mean()), 4),
        "actual_rate": round(float(yt.mean()), 4),
        "expected_over_actual": round(float(p.mean() / yt.mean()), 4),
    }

results = [report("Logistic regression", p_lr_te, y_te),
           report("XGBoost (raw)", p_xgb_te, y_te),
           report("XGBoost + isotonic", p_cal_te, y_te)]
for r in results:
    print(r)

# calibration curve on the test split, by decile of predicted probability
def calib_table(p, yt, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"p": p, "y": yt, "b": q}).groupby("b").agg(
        predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    return t.reset_index(drop=True)

cal_raw = calib_table(p_xgb_te, y_te)
cal_iso = calib_table(p_cal_te, y_te)
final_name = "XGBoost + isotonic" if use_isotonic else "XGBoost (raw, already calibrated)"

# -------------------------------------------- 5. decision layer
# Business assumptions, stated openly and adjustable in the dashboard:
MARGIN = 0.30          # contribution margin on subscription revenue
HORIZON_M = 12         # months of revenue considered at risk
COST = 25.0            # cost of one retention contact / offer
UPLIFT = 0.30          # share of would-be churners actually saved by contact

mc_te = df.loc[idx_te, "MonthlyCharges"].values
value_te = mc_te * HORIZON_M * MARGIN          # margin at risk per customer
ev_te = p_final_te * UPLIFT * value_te - COST  # expected value of contacting

def campaign(mask):
    """Net expected profit of contacting the customers in `mask`."""
    if mask.sum() == 0:
        return {"contacted": 0, "net": 0.0, "saved_margin": 0.0, "cost": 0.0,
                "precision": None, "recall": 0.0}
    saved = (p_final_te[mask] * UPLIFT * value_te[mask]).sum()
    cost = COST * mask.sum()
    return {
        "contacted": int(mask.sum()),
        "net": round(float(saved - cost), 2),
        "saved_margin": round(float(saved), 2),
        "cost": round(float(cost), 2),
        "precision": round(float(precision_score(y_te, mask, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, mask, zero_division=0)), 4),
    }

strategies = {
    "contact everyone": campaign(np.ones_like(y_te, dtype=bool)),
    "threshold 0.5": campaign(p_final_te >= 0.5),
    "top 20% by probability": campaign(p_final_te >= np.quantile(p_final_te, 0.80)),
    "expected value > 0": campaign(ev_te > 0),
}

# best single global probability threshold, for comparison
grid = np.linspace(0.01, 0.95, 95)
nets = [campaign(p_final_te >= t)["net"] for t in grid]
best_i = int(np.argmax(nets))
best_thr = float(grid[best_i])
strategies[f"best global threshold ({best_thr:.2f})"] = campaign(p_final_te >= best_thr)

for k, v in strategies.items():
    print(f"{k:34s} contacted={v['contacted']:5d} net=${v['net']:>10,.0f}")

# -------------------------------------------- 6. retention priority list
prio = pd.DataFrame({
    "customerID": df.loc[idx_te, ID].values,
    "churn_probability": np.round(p_final_te, 4),
    "monthly_charges": mc_te,
    "margin_at_risk_12m": np.round(value_te, 2),
    "expected_value_of_contact": np.round(ev_te, 2),
    "contract": df.loc[idx_te, "Contract"].values,
    "tenure_months": df.loc[idx_te, "tenure"].values,
    "actually_churned": y_te,
}).sort_values("expected_value_of_contact", ascending=False)
prio.to_csv("outputs/retention_priority_list.csv", index=False)

top200_ev = prio.head(200)
by_prob = prio.sort_values("churn_probability", ascending=False).head(200)
compare_top200 = {
    "ranked_by_expected_value": {
        "margin_at_risk_covered": round(float(top200_ev["margin_at_risk_12m"].sum()), 2),
        "true_churners_in_list": int(top200_ev["actually_churned"].sum())},
    "ranked_by_probability": {
        "margin_at_risk_covered": round(float(by_prob["margin_at_risk_12m"].sum()), 2),
        "true_churners_in_list": int(by_prob["actually_churned"].sum())},
}
print(json.dumps(compare_top200, indent=2))

# -------------------------------------------- 7. save
out = {
    "dataset": {"source": "IBM Telco Customer Churn (public sample)",
                "rows": int(len(df)), "churn_rate": round(float(y.mean()), 4),
                "split": {"train": int(len(y_tr)), "calibration": int(len(y_cal)),
                          "test": int(len(y_te))}},
    "models": results,
    "calibration_raw_deciles": cal_raw.round(4).to_dict(orient="records"),
    "calibration_isotonic_deciles": cal_iso.round(4).to_dict(orient="records"),
    "business_assumptions": {"contribution_margin": MARGIN, "horizon_months": HORIZON_M,
                             "contact_cost_usd": COST, "retention_uplift": UPLIFT},
    "campaign_strategies": strategies,
    "best_global_threshold": round(best_thr, 3),
    "final_model": final_name,
    "calibration_decision": {"holdout_brier_raw": round(float(brier_raw_eval),4), "holdout_brier_isotonic": round(float(brier_iso_eval),4), "isotonic_applied": bool(use_isotonic)},
    "top200_comparison": compare_top200,
}
with open("outputs/results.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nwrote outputs/results.json and outputs/retention_priority_list.csv")
