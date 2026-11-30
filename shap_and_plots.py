"""SHAP churn drivers + the figures used in the README and the portfolio cover."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
import shap

warnings.filterwarnings("ignore")
SEED = 42
NAVY, TEAL, GOLD, INK = "#14213d", "#1f8a8a", "#d4a017", "#14213d"
plt.rcParams.update({"figure.dpi": 130, "font.size": 10,
                     "axes.edgecolor": "#9aa4b1", "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": "#5b6573",
                     "ytick.color": "#5b6573"})

df = pd.read_csv("data/telco.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["y"] = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["customerID", "Churn", "y"]); y = df["y"].values
num = X.select_dtypes(include=[np.number]).columns.tolist()
cat = [c for c in X.columns if c not in num]

X_tr, X_tmp, y_tr, y_tmp, i_tr, i_tmp = train_test_split(
    X, y, df.index.values, test_size=.40, stratify=y, random_state=SEED)
X_cal, X_te, y_cal, y_te, i_cal, i_te = train_test_split(
    X_tmp, y_tmp, i_tmp, test_size=.50, stratify=y_tmp, random_state=SEED)

pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), num),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
model = Pipeline([("pre", pre), ("clf", XGBClassifier(
    n_estimators=400, max_depth=2, learning_rate=0.02, subsample=0.7,
    colsample_bytree=0.8, reg_lambda=10, min_child_weight=10,
    eval_metric="logloss", random_state=SEED))]).fit(X_tr, y_tr)

feat_names = (num + list(model.named_steps["pre"]
                         .named_transformers_["cat"]
                         .get_feature_names_out(cat)))
Xte_enc = model.named_steps["pre"].transform(X_te)
if hasattr(Xte_enc, "toarray"):
    Xte_enc = Xte_enc.toarray()

expl = shap.TreeExplainer(model.named_steps["clf"])
sv = expl.shap_values(Xte_enc)
mean_abs = np.abs(sv).mean(0)
order = np.argsort(mean_abs)[::-1]
top = [(feat_names[i], float(mean_abs[i]),
        float(np.corrcoef(Xte_enc[:, i], sv[:, i])[0, 1]) if Xte_enc[:, i].std() > 0 else 0.0)
       for i in order[:12]]
json.dump([{"feature": f, "mean_abs_shap": round(v, 5),
            "direction": "raises churn risk" if c > 0 else "lowers churn risk"}
           for f, v, c in top], open("outputs/shap_drivers.json", "w"), indent=2)
print("top drivers:", [t[0] for t in top[:6]])

res = json.load(open("outputs/results.json"))
p_te = model.predict_proba(X_te)[:, 1]

# ---- figure 1: calibration curve -------------------------------------------
fig, ax = plt.subplots(figsize=(5.4, 4.2))
d = pd.DataFrame(res["calibration_raw_deciles"])
ax.plot([0, d.actual.max()*1.1], [0, d.actual.max()*1.1], "--", color="#9aa4b1", lw=1.2,
        label="perfect calibration")
ax.plot(d.predicted, d.actual, "o-", color=TEAL, lw=2.4, ms=7, label="model, by decile")
ax.set_xlabel("Predicted churn probability"); ax.set_ylabel("Observed churn rate")
ax.set_title("Predicted vs observed, held-out customers", loc="left", color=INK)
ax.legend(frameon=False); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig("outputs/fig_calibration.png"); plt.close(fig)

# ---- figure 2: net profit by strategy ---------------------------------------
s = res["campaign_strategies"]
labels = ["Contact\neveryone", "Threshold\n0.50", "Top 20% by\nprobability",
          f"Best global\nthreshold", "Target by\nexpected value"]
keys = ["contact everyone", "threshold 0.5", "top 20% by probability",
        [k for k in s if k.startswith("best global")][0], "expected value > 0"]
vals = [s[k]["net"] for k in keys]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
cols = [GOLD if v < 0 else (NAVY if k == "expected value > 0" else TEAL)
        for v, k in zip(vals, keys)]
ax.bar(labels, vals, color=cols)
for x, v in enumerate(vals):
    ax.text(x, v + (400 if v > 0 else -900), f"${v:,.0f}", ha="center",
            fontweight="bold", fontsize=10)
ax.axhline(0, color="#5b6573", lw=1)
ax.set_ylabel("Net expected profit (USD)")
ax.set_title("Who to contact: net value of each retention policy", loc="left", color=INK)
ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig("outputs/fig_strategies.png"); plt.close(fig)

# ---- figure 3: SHAP summary --------------------------------------------------
plt.figure()
shap.summary_plot(sv, Xte_enc, feature_names=feat_names, max_display=12, show=False)
plt.title("What drives churn risk", loc="left")
plt.tight_layout(); plt.savefig("outputs/fig_shap.png", dpi=130); plt.close()

# ---- figure 4: cumulative margin protected ----------------------------------
mc = df.loc[i_te, "MonthlyCharges"].values
value = mc * 12 * 0.30
ev = p_te * 0.30 * value - 25.0
o_ev = np.argsort(ev)[::-1]; o_p = np.argsort(p_te)[::-1]
cum_ev = np.cumsum(value[o_ev] * y_te[o_ev]) / 1000
cum_p = np.cumsum(value[o_p] * y_te[o_p]) / 1000
k = np.arange(1, len(y_te) + 1)
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(k, cum_ev, color=NAVY, lw=2.6, label="ranked by expected value")
ax.plot(k, cum_p, color=TEAL, lw=2.2, ls="--", label="ranked by churn probability")
ax.axvline(200, color=GOLD, lw=1.4)
ax.text(210, cum_ev.max()*0.25, "first 200 contacts", color=GOLD, fontsize=9)
ax.set_xlabel("Customers contacted (ranked)")
ax.set_ylabel("Margin at risk actually captured (US$ 000)")
ax.set_title("Ranking by value captures more money than ranking by risk",
             loc="left", color=INK)
ax.legend(frameon=False); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig("outputs/fig_ranking.png"); plt.close(fig)

print("figures written to outputs/")
