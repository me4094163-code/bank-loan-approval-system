from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
import joblib

app = FastAPI(
    title="Bank Loan Approval Prediction API",
    version="1.0"
)

model = joblib.load("voting_loan_model.pkl")

class LoanApplication(BaseModel):
    person_age: int = Field(..., ge=18, le=100, example=28)
    person_income: int = Field(..., gt=0, example=55000)
    person_home_ownership: Literal["MORTGAGE", "OTHER", "OWN", "RENT"] = "RENT"
    person_emp_length: float = Field(..., ge=0, le=60, example=4.0)
    loan_intent: Literal[
        "DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT",
        "MEDICAL", "PERSONAL", "VENTURE"
    ] = "PERSONAL"
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"] = "B"
    loan_amnt: int = Field(..., gt=0, example=10000)
    loan_int_rate: float = Field(..., ge=0, le=40, example=10.5)
    loan_percent_income: float = Field(..., ge=0, le=1, example=0.18)
    cb_person_default_on_file: Literal["N", "Y"] = "N"
    cb_person_cred_hist_length: int = Field(..., ge=0, le=50, example=5)

@app.get("/")
def home():
    return {"status": "online", "message": "Loan Approval API is running!"}

@app.post("/predict")
def predict_loan(data: LoanApplication):
    try:
        input_df = pd.DataFrame([data.model_dump()])
        prediction = int(model.predict(input_df)[0])
        approval_prob = float(model.predict_proba(input_df)[0][1])

        return {
            "prediction": prediction,
            "decision": "Approved" if prediction == 1 else "Rejected",
            "approval_probability": round(approval_prob * 100, 2),
            "rejection_probability": round((1 - approval_prob) * 100, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))