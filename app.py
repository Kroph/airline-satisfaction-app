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
SCALE = [NA, 1, 2, 3, 4, 5]

st.set_page_config(page_title="Airline Passenger Satisfaction", page_icon="✈️", layout="wide")

# Ratings grouped the way a passenger experiences a trip
GROUPS = {
    "🧳 Booking & airport": [
        "Ease of Online Booking", "Departure and Arrival Time Convenience",
        "Check-in Service", "Online Boarding", "Gate Location", "Baggage Handling",
    ],
    "💺 Comfort": [
        "Seat Comfort", "Leg Room Service", "Cleanliness",
    ],
    "🍽️ Service & entertainment": [
        "Food and Drink", "In-flight Service", "On-board Service",
        "In-flight Wifi Service", "In-flight Entertainment",
    ],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(pu.rating_cols + pu.baggage_cols)

# Passenger inputs and their defaults
DEFAULTS = {"gender": "Female", "customer": "Returning", "travel": "Business", "cls": "Business",
            "age": 40, "dist": 844, "dep": 0, "arr": 0}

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
    return {"is_delayed": "Flight was delayed", "arr_minus_dep": "Arrival vs departure delay",
            "online_avg": "Average online experience",
            "comfort_avg": "Average comfort"}.get(n, n)


model, bg, opts = load()


# ---------------------------------------------------------------- state helpers
def init_state():
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    for c in pu.rating_cols + pu.baggage_cols:
        st.session_state.setdefault(f"r_{c}", 4)


def set_ratings(v):
    for c in pu.rating_cols:
        st.session_state[f"r_{c}"] = v
    for c in pu.baggage_cols:  # baggage has no N/A
        st.session_state[f"r_{c}"] = 1 if v == NA else v


def choice(label, options, key, fallback, **kw):
    """Button group that can never end up empty.

    Some Streamlit versions let a click on the selected button deselect it even with
    required=True. If that happens, put the previous choice back.
    """
    last = f"_last_{key}"

    def keep():
        if st.session_state.get(key) is None:
            st.session_state[key] = st.session_state.get(last, fallback)

    v = st.segmented_control(label, options, key=key, required=True, on_change=keep, **kw)
    if v is None:  # safety net (e.g. very first run)
        v = st.session_state.get(last, fallback)
    st.session_state[last] = v
    return v


def reset_all():
    st.session_state.update(DEFAULTS)
    set_ratings(4)


init_state()

# ---------------------------------------------------------------- header
st.title("✈️ Will this passenger be satisfied?")
st.write("Describe a passenger and rate their trip. The prediction updates instantly, "
         "and shows what pushed it up or down.")

result_box = st.container()  # filled in once the inputs are read, but shown at the top

left_col, right_col = st.columns([1, 2])

with left_col:
    st.subheader("Passenger & flight")
    choice("Gender", opts["categories"]["Gender"], "gender", DEFAULTS["gender"])
    choice("Customer type", opts["categories"]["Customer Type"], "customer",
           DEFAULTS["customer"], help="First-time or returning customer of the airline.")
    choice("Type of travel", opts["categories"]["Type of Travel"], "travel", DEFAULTS["travel"])
    choice("Class", opts["categories"]["Class"], "cls", DEFAULTS["cls"])
    lo, hi, _ = opts["age"]
    st.number_input("Age", lo, hi, step=1, key="age")
    lo, hi, _ = opts["flight_distance"]
    st.number_input("Flight distance", lo, hi * 2, step=50, key="dist",
                    help="As recorded in the training data.")
    d1, d2 = st.columns(2)
    d1.number_input("Departure delay (min)", 0, opts["delay_max"] * 2, key="dep")
    d2.number_input("Arrival delay (min)", 0, opts["delay_max"] * 2, key="arr")

ratings = {}
with right_col:
    st.subheader("Service ratings")
    st.caption("1 = very poor, 5 = excellent. Pick **N/A** if the passenger did not use the "
               "service (the model treats this differently from a low rating).")
    q1, q2, q3, _ = st.columns([1, 1, 1, 3])
    q1.button("All N/A", on_click=set_ratings, args=(NA,))
    q2.button("All 5", on_click=set_ratings, args=(5,))
    q3.button("All 1", on_click=set_ratings, args=(1,))

    tabs = st.tabs(list(GROUPS))
    for tab, cols in zip(tabs, GROUPS.values()):
        with tab:
            for c in cols:
                options = SCALE[1:] if c in pu.baggage_cols else SCALE
                v = choice(c, options, f"r_{c}", 4)
                ratings[c] = 0 if v == NA else int(v)  # N/A -> 0 code the pipeline expects
#                st.write("DEBUG:", repr(v), repr(NA), v == NA, ratings[c])

# ---------------------------------------------------------------- predict (live)
s = st.session_state
row = pd.DataFrame([{
    "Gender": s.gender or DEFAULTS["gender"], "Customer Type": s.customer or DEFAULTS["customer"],
    "Type of Travel": s.travel or DEFAULTS["travel"], "Class": s.cls or DEFAULTS["cls"],
    "Age": s.age, "Flight Distance": s.dist, "Departure Delay": s.dep, "Arrival Delay": s.arr,
    **ratings,
}])[pu.ALL_FEATURES]

proba = float(model.predict_proba(row)[0, 1])
satisfied = proba >= 0.5
n_na = sum(ratings[c] == 0 for c in pu.rating_cols)

sv, scale = None, None
try:
    pre = model[:-1]
    names = [pretty(n) for n in pre.get_feature_names_out()]
    explainer, scale = get_explainer()
    sv = explainer(pre.transform(row))
    sv.feature_names = names
    vals = np.asarray(sv.values)[0]
except Exception as e:
    st.error(f"Explanation failed: {e}")

with result_box:
    with st.container(border=True):
        left, right = st.columns([1, 2])
        with left:
            st.metric("Chance of being satisfied", f"{proba:.0%}")
            st.progress(proba)
            if satisfied:
                st.success("Likely **satisfied**")
            else:
                st.error("Likely **neutral or dissatisfied**")
            if n_na:
                st.caption(f"{n_na} of {len(pu.rating_cols)} ratings are N/A.")
            st.button("↺ Reset to defaults", on_click=reset_all)
        with right:
            if sv is not None:
                order = np.argsort(vals)
                helps = [i for i in order[::-1][:3] if vals[i] > 0]
                hurts = [i for i in order[:3] if vals[i] < 0]
                h1, h2 = st.columns(2)
                h1.markdown("**👍 Biggest boosts**")
                for i in helps:
                    h1.markdown(f"- {sv.feature_names[i]}")
                if not helps:
                    h1.caption("Nothing stands out.")
                h2.markdown("**👎 Biggest drags**")
                for i in hurts:
                    h2.markdown(f"- {sv.feature_names[i]}")
                if not hurts:
                    h2.caption("Nothing stands out.")

# ---------------------------------------------------------------- details
if sv is not None:
    st.subheader("Why this prediction? (SHAP)")
    shap.plots.waterfall(sv[0], max_display=12, show=False)
    st.pyplot(plt.gcf())
    plt.close("all")
    st.caption(f"Bars show each input's push on the prediction ({scale} scale). "
               "Red raises, blue lowers the satisfied score. "
               "“is N/A” means that rating was marked Not applicable.")

st.caption("Demo model trained on a public airline-satisfaction dataset. "
           "Predictions are illustrative, not a guarantee for any real passenger.")
