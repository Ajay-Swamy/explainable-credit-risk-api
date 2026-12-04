# Explainable Credit Risk API

Predict the chance a loan applicant will default, and see **why**. An XGBoost model with SHAP explanations, served through a FastAPI backend and a web interface.

![Screenshot of the app](loan_screenshot.png)

**Live demo:**  https://explainable-credit-risk-api-1.onrender.com

## Features

- **Default probability** for a loan application, calibrated so the percentage can be read as a real likelihood
- **Risk decision** using a tuned decision threshold, not a default 50% cutoff
- **Explanations** that show which details raised or lowered the risk for each application (SHAP)
- **Web interface** with a live risk dial and factor bars, plus two example borrowers to try
- **REST API** with automatic documentation at `/docs`

## Tech stack

| Layer | Tools |
|---|---|
| Modeling | scikit-learn, XGBoost, SHAP |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | HTML, CSS, vanilla JavaScript |
| Deployment | Render |

## How it works

1. **Data cleaning:** duplicates removed, and impossible values filtered out (ages outside 18-100, employment length longer than age or above 60 years, non-positive loan amounts).
2. **Preprocessing:** median imputation for numeric columns, one-hot encoding for categorical ones, inside a scikit-learn `Pipeline`.
3. **Models compared:** Logistic Regression and XGBoost, using 5-fold stratified cross-validation. Class imbalance is handled with class weights.
4. **Tuning:** XGBoost hyperparameters searched with `RandomizedSearchCV`, optimizing average precision.
5. **Calibration:** sigmoid calibration (`CalibratedClassifierCV`) so that predicted probabilities are meaningful.
6. **Threshold:** chosen from the precision-recall curve to maximize F1.
7. **Explainability:** SHAP `TreeExplainer` values show each feature's push toward or away from default.

> Add your final test metrics here (ROC-AUC, precision, recall, F1) from the notebook.

## Project structure

```
.
├── main.py                       # FastAPI app (API + serves the UI)
├── requirements.txt
├── .python-version
├── credit_risk_model.pkl         # calibrated model
├── best_threshold.pkl            # decision threshold
├── Explainable_Credit_Risk.ipynb # EDA, training, evaluation, SHAP
├── data/                         # training data
└── static/
    ├── index.html
    ├── style.css
    └── script.js
```

## Run locally

**Windows (PowerShell)**

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

**macOS / Linux**

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000` for the app, or `http://127.0.0.1:8000/docs` for the interactive API docs.

> The `.pkl` files must be created with the same scikit-learn and XGBoost versions listed in `requirements.txt`. If you change versions, re-run the notebook and save the model again.

## API

### `POST /predict`

Returns the default probability and the decision.

```json
{
  "person_age": 22,
  "person_income": 20000,
  "person_home_ownership": "RENT",
  "person_emp_length": 0,
  "loan_intent": "MEDICAL",
  "loan_grade": "F",
  "loan_amnt": 15000,
  "loan_int_rate": 18.5,
  "loan_percent_income": 0.75,
  "cb_person_default_on_file": "Y",
  "cb_person_cred_hist_length": 2
}
```

Response:

```json
{
  "default_probability": 0.956,
  "default_prediction": 1,
  "threshold": 0.5135,
  "result": "High Risk"
}
```

### `POST /explain?top_n=5`

Takes the same request body. Returns the probability, the decision, and the top factors with their SHAP values.

```json
{
  "default_probability": 0.956,
  "result": "High Risk",
  "top_factors": [
    {"feature": "loan_percent_income", "shap_value": 1.42, "effect": "increases risk"}
  ]
}
```

A positive `shap_value` pushes toward default and a negative one pushes toward repayment. Values are in log-odds, not percentage points.

### Input fields

| Field | Values |
|---|---|
| `person_home_ownership` | `RENT`, `OWN`, `MORTGAGE`, `OTHER` |
| `loan_intent` | `PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION` |
| `loan_grade` | `A` to `G` |
| `cb_person_default_on_file` | `Y`, `N` |
| `loan_percent_income` | loan amount divided by income (0 to 1) |

## Deploy on Render

1. Push this repository to GitHub, including both `.pkl` files and the `static/` folder.
2. Create a new **Web Service** on Render and connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

The free tier sleeps when idle, so the first request after a pause can take up to a minute.

## Limitations

- The model is trained on a public dataset and is meant to demonstrate the technique. It is **not** suitable for real lending decisions.
- The saved model is a calibrated ensemble of five XGBoost models. SHAP explains the first of these, so the factor ranking closely reflects the final prediction but is not an exact breakdown of the calibrated probability.
- The model has not been checked for fairness across demographic groups.

## License

Add a license of your choice (MIT is a common option for portfolio projects).
