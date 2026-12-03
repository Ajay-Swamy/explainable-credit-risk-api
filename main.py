from contextlib import asynccontextmanager

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

BASE = Path(__file__).parent
ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = joblib.load(BASE / "credit_risk_model.pkl")
    ml["model"] = model
    ml["threshold"] = float(joblib.load(BASE / "best_threshold.pkl"))

    # The saved model is CalibratedClassifierCV (5 folds). SHAP needs the
    # underlying tree model, so use the pipeline from the first fold.
    pipe = model.calibrated_classifiers_[0].estimator
    ml["preprocessor"] = pipe.named_steps["preprocessor"]
    ml["classifier"] = pipe.named_steps["classifier"]
    ml["feature_names"] = [
        n.split("__", 1)[-1] for n in ml["preprocessor"].get_feature_names_out()
    ]
    ml["explainer"] = shap.TreeExplainer(ml["classifier"])
    yield
    ml.clear()


app = FastAPI(title="Explainable Credit Risk API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*']
)
class LoanApplication(BaseModel):
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int


def predict_one(df: pd.DataFrame):
    probability = float(ml["model"].predict_proba(df)[0, 1])
    prediction = int(probability >= ml["threshold"])
    return probability, prediction


@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.post("/predict")
def predict(data: LoanApplication):
    df = pd.DataFrame([data.model_dump()])
    probability, prediction = predict_one(df)
    return {
        "default_probability": round(probability, 4),
        "default_prediction": prediction,
        "threshold": round(ml["threshold"], 4),
        "result": "High Risk" if prediction == 1 else "Low Risk",
    }


@app.post("/explain")
def explain(data: LoanApplication, top_n: int = 5):
    df = pd.DataFrame([data.model_dump()])
    probability, prediction = predict_one(df)

    try:
        X_t = ml["preprocessor"].transform(df)
        if hasattr(X_t, "toarray"):  # sparse -> dense
            X_t = X_t.toarray()
        shap_vals = np.asarray(ml["explainer"].shap_values(X_t))[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SHAP failed: {e}")

    factors = [
        {
            "feature": name,
            "shap_value": round(float(v), 4),
            "effect": "increases risk" if v > 0 else "decreases risk",
        }
        for name, v in zip(ml["feature_names"], shap_vals)
    ]
    factors.sort(key=lambda f: abs(f["shap_value"]), reverse=True)

    return {
        "default_probability": round(probability, 4),
        "result": "High Risk" if prediction == 1 else "Low Risk",
        "top_factors": factors[:top_n],
    }