"""Portfolio cover image, same design language as the other case studies."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

NAVY, TEAL, GOLD, BG, GREY = "#14213d", "#1f8a8a", "#d4a017", "#f7f8fa", "#5b6573"
res = json.load(open("outputs/results.json"))
s = res["campaign_strategies"]
best_key = [k for k in s if k.startswith("best global")][0]

W, H = 10.0, 7.5
fig = plt.figure(figsize=(W, H), dpi=120)
fig.patch.set_facecolor(BG)

fig.patches.append(Rectangle((0, 1 - 132/750), 1, 132/750, transform=fig.transFigure,
                             facecolor=NAVY, zorder=0))
fig.text(0.038, 0.918, "Customer Churn Prediction", color="white",
         fontsize=25, fontweight="bold", va="center")
fig.text(0.038, 0.868, "Calibrated probabilities  →  who to contact, and what it is worth",
         color="#b9c4d2", fontsize=13, va="center")

tiles = [("0.645", "PR-AUC on held-out customers"),
         ("1.008", "predicted / actual churn"),
         ("+$11.5K", "net value vs −$5.1K if you contact all")]
x0, w, gap = 0.038, 0.294, 0.015
for i, (big, small) in enumerate(tiles):
    x = x0 + i * (w + gap)
    fig.patches.append(Rectangle((x, 0.735), w, 0.105, transform=fig.transFigure,
                                 facecolor="white", edgecolor="#e2e6ec", zorder=1))
    fig.patches.append(Rectangle((x, 0.735), 0.005, 0.105, transform=fig.transFigure,
                                 facecolor=TEAL, zorder=2))
    fig.text(x + 0.022, 0.805, big, fontsize=20, fontweight="bold", color=NAVY, va="center")
    fig.text(x + 0.022, 0.763, small, fontsize=10, color=GREY, va="center")

ax = fig.add_axes([0.085, 0.155, 0.875, 0.515])
ax.set_facecolor(BG)
labels = ["Contact\neveryone", "Threshold\n0.50", "Top 20% by\nprobability",
          "Best global\nthreshold", "Target by\nexpected value"]
keys = ["contact everyone", "threshold 0.5", "top 20% by probability",
        best_key, "expected value > 0"]
vals = [s[k]["net"] for k in keys]
cols = [GOLD, TEAL, TEAL, TEAL, NAVY]
ax.bar(labels, vals, color=cols, width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + (420 if v > 0 else -1000), f"${v:,.0f}", ha="center",
            fontweight="bold", fontsize=11, color=NAVY)
ax.axhline(0, color="#5b6573", lw=1)
ax.set_ylabel("Net expected profit on 1,409 customers (USD)", fontsize=10, color=GREY)
ax.set_title("A churn score is only useful once it chooses who to call",
             loc="left", fontsize=13, color=NAVY, pad=10)
ax.grid(axis="y", alpha=.25)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.tick_params(labelsize=10, colors=GREY)

fig.text(0.038, 0.045, "Python  ·  scikit-learn  ·  XGBoost  ·  SHAP  ·  Streamlit",
         fontsize=11, color=GREY)
fig.text(0.962, 0.045, "Abdellah El Khamlichi  ·  cerdata.org",
         fontsize=11, color=NAVY, fontweight="bold", ha="right")

fig.savefig("outputs/cover_churn.png", facecolor=BG)
print("outputs/cover_churn.png")
