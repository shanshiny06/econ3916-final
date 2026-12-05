import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Ames Home Price Predictor", page_icon="🏠")

@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")

b = load_bundle()
model, template, q = b["model"], b["template"], b["resid_quantiles"]

st.title("🏠 Ames Home Price Predictor")
st.write(
    "Estimate the sale price of a home in Ames, Iowa. Adjust the features on the left; "
    "all other characteristics are set to those of a typical Ames home."
)

# ---------- Inputs ----------
st.sidebar.header("Home features")
default_nbhd = template["Neighborhood"]
nbhd = st.sidebar.selectbox("Neighborhood", b["neighborhoods"],
                            index=b["neighborhoods"].index(default_nbhd))
qual = st.sidebar.slider("Overall quality (1 = very poor, 10 = excellent)", 1, 10,
                         int(template["OverallQual"]))
area = st.sidebar.slider("Above-ground living area (sq ft)", 500, 4000,
                         int(template["GrLivArea"]), step=50)
year = st.sidebar.slider("Year built", 1880, 2010, int(template["YearBuilt"]))
cars = st.sidebar.slider("Garage size (cars)", 0, 4, int(template["GarageCars"]))
level = st.sidebar.radio("Prediction interval", ["80%", "95%"])


def make_house(area_value):
    h = dict(template)
    h["Neighborhood"] = nbhd
    h["OverallQual"] = qual
    h["YearBuilt"] = year
    h["GarageYrBlt"] = year
    h["YearRemodAdd"] = max(template["YearRemodAdd"], year)
    # keep floor areas consistent with total living area
    ratio = area_value / template["GrLivArea"]
    h["GrLivArea"] = area_value
    h["1stFlrSF"] = template["1stFlrSF"] * ratio
    h["2ndFlrSF"] = template["2ndFlrSF"] * ratio
    h["GarageCars"] = cars
    per_car = template["GarageArea"] / max(template["GarageCars"], 1)
    h["GarageArea"] = per_car * cars
    return h


lo_q, hi_q = (q[0.10], q[0.90]) if level == "80%" else (q[0.025], q[0.975])

# ---------- Prediction ----------
log_pred = model.predict(pd.DataFrame([make_house(area)]))[0]
pred, low, high = np.exp(log_pred), np.exp(log_pred + lo_q), np.exp(log_pred + hi_q)

st.subheader("Estimated sale price")
c1, c2, c3 = st.columns(3)
c1.metric("Low", f"${low:,.0f}")
c2.metric("Point estimate", f"${pred:,.0f}")
c3.metric("High", f"${high:,.0f}")
st.write(
    f"We expect about **{level}** of homes like this to sell between "
    f"**\\${low:,.0f}** and **\\${high:,.0f}**. A single number would hide this uncertainty."
)

# ---------- Chart that updates with the inputs ----------
grid = np.arange(500, 4001, 50)
logs = model.predict(pd.DataFrame([make_house(a) for a in grid]))
fig, ax = plt.subplots(figsize=(7, 4))
ax.fill_between(grid, np.exp(logs + lo_q), np.exp(logs + hi_q), alpha=0.25,
                label=f"{level} prediction interval")
ax.plot(grid, np.exp(logs), label="Point estimate")
ax.errorbar([area], [pred], yerr=[[pred - low], [high - pred]], fmt="o", color="red",
            capsize=5, label="Your home")
ax.set_xlabel("Above-ground living area (sq ft)")
ax.set_ylabel("Predicted sale price (USD)")
ax.yaxis.set_major_formatter(lambda v, _: f"${v/1000:.0f}k")
ax.set_title("Predicted price by living area, holding your other choices fixed")
ax.legend()
st.pyplot(fig)

# ---------- Honest caveats ----------
with st.expander("How accurate is this, and when should I not trust it?"):
    lo_ci, hi_ci = b["test_rmse_ci"]
    st.write(f"""
- **Model:** LASSO regression on log sale price, trained on 1,166 Ames home sales (2006–2010).
- **Accuracy:** on 292 held-out homes, the typical error was about {b['test_rmse']*100:.0f}% of the price
  (RMSE on log price = {b['test_rmse']:.3f}, 95% CI {lo_ci:.3f}–{hi_ci:.3f}).
- **Intervals** come from the model's actual errors on those held-out homes.
- **Do not rely on it** for homes outside Ames, for sales after 2010 (market conditions have changed),
  for very large or unusual homes (few examples in the data), or for non-standard sales such as foreclosures.
- This is a prediction tool: it does **not** say what *causes* prices to change.
""")
