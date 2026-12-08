# ✈️ Airline Passenger Satisfaction

A machine learning model and Streamlit app that predicts whether an airline passenger was **satisfied** or **neutral/dissatisfied** based on passenger details, flight information and service ratings. The app returns the probability of satisfaction and explains each prediction with SHAP.

🚀 **Live app and results: https://airline-satisfaction-app-6gfzh9nshgjjp2xrnlgznz.streamlit.app/**

> ⚠️ **The project's codebase lives in the [`model`](../../tree/model) branch.**
> To run, train, or reproduce the results, switch to it:
> ```bash
> git checkout model
> ```

## Dataset

[Airline Passenger Satisfaction (Kaggle)](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction): 129,880 passenger records, 24 columns.

Target variable: `satisfaction` (satisfied vs. neutral or dissatisfied).

**Features (22):**

| Group | Features |
|---|---|
| Passenger & flight | Gender, Customer Type, Type of Travel, Class, Age, Flight Distance |
| Delays | Departure Delay, Arrival Delay |
| Service ratings (1–5, 0 = no rating given) | Departure and Arrival Time Convenience, Ease of Online Booking, Check-in Service, Online Boarding, Gate Location, On-board Service, Seat Comfort, Leg Room Service, Cleanliness, Food and Drink, In-flight Service, In-flight Wifi Service, In-flight Entertainment |
| Service rating (1–5) | Baggage Handling |

## Project Overview

1. **Data preparation.** The data is split 80/20 (stratified, seed 42). All preprocessing (imputation, scaling, encoding, feature selection) is part of a single scikit-learn `Pipeline` and is re-fitted inside every cross-validation fold, so no information leaks from validation data.
2. **Preprocessing experiments:**
   - handling of zero ratings (a `0` means no rating was given): keep as is, impute the median, or impute and add a missing-rating indicator;
   - rating encoding: ordinal (`StandardScaler`) or One-Hot;
   - delay features: raw values, `log1p`, extended set (`is_delayed`, `arr_minus_dep`), or dropping arrival delay;
   - feature selection (mutual information, L1) and PCA.
3. **Models:** Logistic Regression, HistGradientBoosting, XGBoost, compared with stratified 5-fold cross-validation (ROC-AUC as the primary metric, F1 as secondary). The deployed model is **XGBoost**.
4. **Interpretability.** SHAP summary and waterfall plots show how each feature contributes to a prediction.
5. **Error analysis.** Error rates were analyzed by passenger groups (customer type, class, travel type, flight distance, delay, rating level).
6. **App.** Enter passenger details and service ratings, click *Predict*, and get the satisfaction probability, the predicted class and a SHAP explanation. For ratings, the *Not applicable* option means "no rating given" and is passed to the pipeline as `0`. Quick-fill buttons (*All Not applicable / All 5 / All 1*) are available.

## Results

Full results, figures and discussion are in the live app and in the technical report `Team7_Week4_TechnicalReport.docx`.

**Cross-validation results (stratified 5-fold):**

| Model / configuration | ROC-AUC | F1 |
|---|---|---|
| LR baseline (zero kept, ordinal, raw delays) | 0.9266 | 0.8503 |
| LR final (imputed + indicators, one-hot, L1) | 0.9790 | 0.9222 |
| HGB baseline (zero kept, ordinal, raw delays) | 0.9938 | 0.9528 |
| HGB final pipeline (imputed + indicators, one-hot, L1) | 0.9930 | 0.9499 |
| HGB default | 0.9946 | n/a |
| HGB tuned (RandomizedSearchCV, 10 configurations) | 0.9948 | n/a |
| XGBoost tuning search | 0.9949 | n/a |

**Test set results (25,976 records, threshold 0.5):**

| Model / configuration | ROC-AUC | F1 | Accuracy |
|---|---|---|---|
| XGBoost (342 trees, other parameters default) | 0.9949 | 0.9558 | 0.9620 |

`n/a` means the value is not reported in the technical report. Test metrics are available only for the 342-tree XGBoost configuration, which is not confirmed as the fully tuned XGBoost model (best-iteration values in the notebook are inconsistent).

**Confusion matrix** (XGBoost, test set of 25,976 records, threshold 0.5):

| Actual \ Predicted | Not satisfied | Satisfied |
|---|---|---|
| Not satisfied | 14,310 | 380 |
| Satisfied | 607 | 10,679 |

**Key findings:**
- Gradient boosting models (HGB, XGBoost) reach ROC-AUC of about 0.995 and clearly outperform logistic regression.
- Preprocessing choices matter mostly for the linear model: imputing zero ratings with missing-rating indicators raised LR ROC-AUC from 0.9266 to 0.9651, and one-hot encoding of ratings raised it to about 0.979. Boosting models were almost insensitive to these choices.
- PCA (90% variance) lowered performance (LR ROC-AUC 0.9790 → 0.9568); L1 feature selection and delay feature engineering had almost no effect.
- Errors are more frequent for first-time customers (6.18% vs. 3.28% for returning) and Economy class (5.45% vs. 2.16% for Business).

## Project Structure (`model` branch)

```
├── app.py               # Streamlit app
├── pipeline_utils.py    # shared pipeline code (used in training and in app.py)
├── model.joblib         # trained Pipeline (preprocessing + XGBoost)
├── background.parquet   # background sample for SHAP
├── options.json         # allowed values and bounds for the form fields
└── requirements.txt
```

> `pipeline_utils.py` must be imported before `joblib.load`, because the saved pipeline references functions defined in this module.

## Getting Started

```bash
git clone <repository-url>
cd <project-folder>
git checkout model

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

The app will open at http://localhost:8501.

## Tech Stack

Python, pandas, NumPy, scikit-learn 1.9.0, XGBoost 3.4.1, SHAP 0.54.1, Streamlit, Matplotlib, joblib, pyarrow.

## Team 7

- Khamidolla Rassul
- Kadirgali Nurdaulet
- Mambetov Daniyal