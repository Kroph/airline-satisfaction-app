"""Shared pipeline code. Imported by the training script AND by app.py.

Everything the saved Pipeline references (FunctionTransformer callables, etc.)
must live in this module, otherwise joblib pickles them as __main__.<name>
and the Streamlit app cannot load model.joblib.
"""
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------- columns
cat_cols = ["Gender", "Customer Type", "Type of Travel", "Class"]
delay_cols = ["Departure Delay", "Arrival Delay"]
num_cols = ["Age", "Flight Distance"]
baggage_cols = ["Baggage Handling"]  # rated 1-5, no zeros
rating_cols = [  # 13 ratings, 0-5 (0 = not applicable); same order as the notebook
    "Departure and Arrival Time Convenience", "Ease of Online Booking",
    "Check-in Service", "Online Boarding", "Gate Location", "On-board Service",
    "Seat Comfort", "Leg Room Service", "Cleanliness", "Food and Drink",
    "In-flight Service", "In-flight Wifi Service", "In-flight Entertainment",
]
ALL_FEATURES = cat_cols + num_cols + delay_cols + rating_cols + baggage_cols

ONLINE_IDX = [rating_cols.index(c) for c in
              ["Ease of Online Booking", "Online Boarding", "In-flight Wifi Service"]]
COMFORT_IDX = [rating_cols.index(c) for c in
               ["Seat Comfort", "Leg Room Service", "Cleanliness",
                "Food and Drink", "In-flight Entertainment"]]


# ------------------------------------------------- custom feature functions
def delay_fn(X, mode):
    if mode == "raw":
        return X
    logged = np.log1p(X)
    if mode == "ext":
        return np.c_[logged, X[:, 0] > 0, X[:, 1] - X[:, 0]]
    return logged


def delay_names(transformer, names):
    extra = ["is_delayed", "arr_minus_dep"] if transformer.kw_args["mode"] == "ext" else []
    return list(names) + extra


def add_aggregates(X):
    return np.c_[X, X[:, ONLINE_IDX].mean(1), X[:, COMFORT_IDX].mean(1)]


def aggregate_names(transformer, names):
    return list(names) + ["online_avg", "comfort_avg"]


def l1_selector():
    return SelectFromModel(LogisticRegression(l1_ratio=1, solver="liblinear", C=0.05))


# ------------------------------------------------------------ pipeline builder
def build(zero="A", enc="ord", delay="raw", agg=False, drop_arr=False,
          sel=None, k=15, pca=False, clf=None):
    imputer = ("passthrough" if zero == "A" else
               SimpleImputer(missing_values=0, strategy="median", add_indicator=(zero == "C")))
    encoder = OneHotEncoder(handle_unknown="ignore") if enc == "ohe" else StandardScaler()

    rating_steps = [("imp", imputer)]
    if agg:
        rating_steps.append(("agg", FunctionTransformer(add_aggregates,
                                                        feature_names_out=aggregate_names)))
    rating_steps.append(("enc", encoder))

    delay_steps = [
        ("imp", SimpleImputer(strategy="median")),
        ("fn", FunctionTransformer(delay_fn, kw_args={"mode": delay},
                                   feature_names_out=delay_names)),
        ("sc", StandardScaler()),
    ]
    preprocess = ColumnTransformer([
        ("rat", Pipeline(rating_steps), rating_cols),
        ("bag", clone(encoder), baggage_cols),
        ("dly", Pipeline(delay_steps), delay_cols[:1] if drop_arr else delay_cols),
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols),
    ], sparse_threshold=0)

    steps = [("pre", preprocess)]
    if sel == "mi":
        steps.append(("sel", SelectKBest(mutual_info_classif, k=k)))
    elif sel == "l1":
        steps.append(("sel", l1_selector()))
    if pca:
        steps.append(("pca", PCA(0.90, random_state=42)))
    steps.append(("clf", clf or LogisticRegression(max_iter=1000)))
    return Pipeline(steps)
