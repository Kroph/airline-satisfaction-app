import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

import pipeline_utils as pu  # must be imported before joblib.load

HERE = Path(__file__).parent
NA = "Not applicable"
CHOICES = [NA, 1, 2, 3, 4, 5]

st.set_page_config(page_title="Airline Passenger Satisfaction", page_icon="✈️", layout="wide")


@st.cache_resource
def load():
    model = joblib.load(HERE / "model.joblib")
    bg = pd.read_parquet(HERE / "background.parquet")
    opts = json.load(open(HERE / "options.json"))
    return model, bg, opts


@st.cache_resource
def get_explainer():
    """Returns (explainer, note about the SHAP scale)."""
    model, bg, _ = load()
    pre, clf = model[:-1], model[-1]
    Zbg = pre.transform(bg)
    name = type(clf).__name__
    if name == "LogisticRegression":
        return shap.LinearExplainer(clf, Zbg), "log-odds"
    if name == "XGBClassifier":
        try:
            return shap.TreeExplainer(clf), "log-odds"
        except Exception:
            pass
    # HistGradientBoosting (or TreeExplainer failure): slower model-agnostic fallback
    f = lambda Z: clf.predict_proba(Z)[:, 1]
    return shap.Explainer(f, shap.maskers.Independent(Zbg[:100])), "probability"


def pretty(n):
    n = n.split("__", 1)[-1]
    if n.startswith("missingindicator_"):
        base, _, val = n[len("missingindicator_"):].rpartition("_")
        return f"{base} is N/A" if val in ("1.0", "True") else f"{base} is not N/A"
    base, _, val = n.rpartition("_")
    if val.replace(".", "", 1).isdigit():  # one-hot level such as "Online Boarding_3.0"
        return f"{base} = {int(float(val))}"
    return n


model, bg, opts = load()

# ---------------------------------------------------------------- inputs
st.title("✈️ Airline Passenger Satisfaction")
st.write("Enter passenger details and service ratings. Choose **Not applicable** when a "
         "service was not used — the model treats it differently from a low rating.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Passenger & flight")
    gender = st.selectbox("Gender", opts["categories"]["Gender"])
    customer = st.selectbox("Customer Type", opts["categories"]["Customer Type"])
    travel = st.selectbox("Type of Travel", opts["categories"]["Type of Travel"])
    cls = st.selectbox("Class", opts["categories"]["Class"])
    lo, hi, med = opts["age"]
    age = st.slider("Age", lo, hi, med)
    lo, hi, med = opts["flight_distance"]
    dist = st.number_input("Flight Distance", lo, hi * 2, med, step=50)
    dep = st.number_input("Departure Delay (min)", 0, opts["delay_max"] * 2, 0)
    arr = st.number_input("Arrival Delay (min)", 0, opts["delay_max"] * 2, 0)

all_rating_cols = pu.rating_cols + pu.baggage_cols
for c in all_rating_cols:
    st.session_state.setdefault(f"r_{c}", 4)


def set_all(v):
    for c in pu.rating_cols:
        st.session_state[f"r_{c}"] = v
    for c in pu.baggage_cols:  # baggage has no N/A
        st.session_state[f"r_{c}"] = 1 if v == NA else v


with c2:
    st.subheader("Service ratings")
    b1, b2, b3 = st.columns(3)
    b1.button("All Not applicable", on_click=set_all, args=(NA,))
    b2.button("All 5", on_click=set_all, args=(5,))
    b3.button("All 1", on_click=set_all, args=(1,))
    ratings = {}
    for c in pu.rating_cols:
        v = st.selectbox(c, CHOICES, key=f"r_{c}")
        ratings[c] = 0 if v == NA else int(v)  # N/A -> 0 code the pipeline expects
    for c in pu.baggage_cols:
        ratings[c] = int(st.selectbox(c, CHOICES[1:], key=f"r_{c}"))

# ---------------------------------------------------------------- predict
if st.button("Predict", type="primary"):
    row = pd.DataFrame([{
        "Gender": gender, "Customer Type": customer, "Type of Travel": travel, "Class": cls,
        "Age": age, "Flight Distance": dist, "Departure Delay": dep, "Arrival Delay": arr,
        **ratings,
    }])[pu.ALL_FEATURES]

    proba = float(model.predict_proba(row)[0, 1])
    m1, m2 = st.columns(2)
    m1.metric("Satisfied probability", f"{proba:.1%}")
    m2.metric("Prediction", "Satisfied" if proba >= 0.5 else "Neutral or dissatisfied")
    n_na = sum(ratings[c] == 0 for c in pu.rating_cols)
    st.caption(f"{n_na} of {len(pu.rating_cols)} service ratings marked Not applicable.")

    st.subheader("Why this prediction? (SHAP)")
    try:
        pre = model[:-1]
        names = [pretty(n) for n in pre.get_feature_names_out()]
        Zrow = pre.transform(row)
        explainer, scale = get_explainer()
        sv = explainer(Zrow)
        sv.feature_names = names
        fig = plt.figure()
        shap.plots.waterfall(sv[0], max_display=12, show=False)
        st.pyplot(plt.gcf())
        plt.close("all")
        st.caption(f"Bars show each input's push on the prediction ({scale} scale). "
                   "Red raises, blue lowers the satisfied score. "
                   "“N/A flag” = that rating was Not applicable.")
    except Exception as e:  # keep the demo alive and show why
        st.error(f"SHAP plot failed: {e}")
