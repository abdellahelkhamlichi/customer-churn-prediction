"""Retention decision dashboard.

The point of this app is not the churn score. It is the slider panel: the
business owns the margin, the contact cost and the uplift, and those three
numbers decide who is worth phoning.
"""
import json
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go

NAVY, TEAL, GOLD = "#14213d", "#1f8a8a", "#d4a017"
st.set_page_config(page_title="Churn Retention Dashboard", layout="wide")


@st.cache_data
def load():
    p = pd.read_csv("outputs/retention_priority_list.csv")
    r = json.load(open("outputs/results.json"))
    d = json.load(open("outputs/shap_drivers.json"))
    return p, r, d


prio, res, drivers = load()

st.title("Customer retention — who is worth contacting")
st.caption(
    "Churn probabilities from a tuned XGBoost model, held-out customers only. "
    "Public IBM Telco sample (7,043 subscribers); not client data."
)

with st.sidebar:
    st.header("Business assumptions")
    st.caption("These belong to the business, not the model. Move them and the call list changes.")
    margin = st.slider("Contribution margin", 0.05, 0.80, 0.30, 0.05)
    horizon = st.slider("Months of revenue at risk", 3, 36, 12, 1)
    cost = st.slider("Cost per retention contact ($)", 5, 100, 25, 5)
    uplift = st.slider("Share of would-be churners saved", 0.05, 0.80, 0.30, 0.05)
    st.divider()
    st.caption(
        "The uplift figure is the weak link in any churn business case: it is an "
        "assumption until a live campaign with a holdout group measures it."
    )

p = prio["churn_probability"].values
mc = prio["monthly_charges"].values
actual = prio["actually_churned"].values

value = mc * horizon * margin
ev = p * uplift * value - cost
contact = ev > 0

saved = (p[contact] * uplift * value[contact]).sum()
spend = cost * contact.sum()
net = saved - spend
net_all = (p * uplift * value).sum() - cost * len(p)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers to contact", f"{contact.sum():,}", f"of {len(p):,}")
c2.metric("Campaign cost", f"${spend:,.0f}")
c3.metric("Net expected profit", f"${net:,.0f}")
c4.metric("vs contacting everyone", f"${net - net_all:,.0f}")

if contact.sum() == 0:
    st.warning("At these assumptions no customer is worth contacting. "
               "That is a real answer: the offer costs more than it rescues.")

left, right = st.columns([3, 2])

with left:
    st.subheader("How far down the list is it still worth calling?")
    order = np.argsort(ev)[::-1]
    cum = np.cumsum(ev[order])
    k = np.arange(1, len(cum) + 1)
    peak = int(np.argmax(cum)) + 1
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=k, y=cum, mode="lines",
                             line=dict(color=NAVY, width=3),
                             name="cumulative expected profit"))
    fig.add_vline(x=peak, line=dict(color=GOLD, width=2, dash="dash"),
                  annotation_text=f"stop at {peak}", annotation_position="top")
    fig.add_hline(y=0, line=dict(color="#9aa4b1", width=1))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Customers contacted, best first",
                      yaxis_title="Cumulative expected profit ($)",
                      plot_bgcolor="white", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("What drives the risk")
    dd = pd.DataFrame(drivers).head(8).iloc[::-1]
    fig2 = go.Figure(go.Bar(x=dd["mean_abs_shap"], y=dd["feature"],
                            orientation="h", marker_color=TEAL))
    fig2.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                       xaxis_title="mean |SHAP|", plot_bgcolor="white")
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Retention priority list")
st.caption("Ranked by expected value of contacting, not by churn probability. "
           "A very likely churner on a cheap plan can be worth less than a "
           "moderate risk on an expensive one.")
out = prio.copy()
out["margin_at_risk"] = np.round(value, 2)
out["expected_value"] = np.round(ev, 2)
out["contact"] = np.where(contact, "yes", "no")
out = out.sort_values("expected_value", ascending=False)[
    ["customerID", "churn_probability", "monthly_charges", "contract",
     "tenure_months", "margin_at_risk", "expected_value", "contact"]]
st.dataframe(out.head(300), use_container_width=True, height=380)
st.download_button("Download the full ranked list (CSV)",
                   out.to_csv(index=False).encode(),
                   "retention_priority_list.csv", "text/csv")

with st.expander("Model quality and what this model cannot tell you"):
    st.table(pd.DataFrame(res["models"]))
    st.markdown(
        "- Calibration was tested on a held-out half of the calibration split and "
        "**not** applied: raw Brier 0.1234 against 0.1241 isotonic. The model's "
        "probabilities were already close to observed frequencies "
        f"({res['models'][1]['expected_over_actual']}x).\n"
        "- The dataset has no event dates, so an out-of-time test is not possible "
        "here. On client data the target is built from an observation window and "
        "tested on a later period.\n"
        "- The uplift slider is an assumption, not a measurement. Validate it with "
        "a holdout group before trusting the profit figures."
    )
