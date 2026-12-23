"""Fraud scoring service: returns a fraud chance and approve / review / block."""
# Run with: python -m uvicorn app:app

import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd

app = FastAPI()
model = joblib.load("model.joblib")
# Below REVIEW_LINE: approve. From BLOCK_LINE up: block. In between: human review.
# 0.03 was chosen by cost on a validation slice; 0.50 is a policy choice.
REVIEW_LINE = 0.03
BLOCK_LINE = 0.50

# Fields with a default of None are optional (often blank in real payments).
class Payment(BaseModel):
    TransactionAmt: float
    C1: float
    C2: float
    D1: float | None = None
    D2: float | None = None
    card6: str | None = None
    ProductCD: str
    P_emaildomain: str | None = None
    card4: str | None = None

@app.get("/health")
def health():
    return {"status": "ok", "clues": model.feature_name_}


@app.post("/score")
def score(payment: Payment):
    row = pd.DataFrame([payment.model_dump()])[model.feature_name_]
    # A missing number must become NaN and words must be categories, as in training.
    num_cols = ["TransactionAmt", "C1", "C2", "D1", "D2"]
    word_cols = ["card6", "ProductCD", "P_emaildomain", "card4"]
    row[num_cols] = row[num_cols].astype("float")
    row[word_cols] = row[word_cols].astype("category")
    chance = float(model.predict_proba(row)[:, 1][0])
    if chance < REVIEW_LINE:
        decision = "approve"
    elif chance < BLOCK_LINE:
        decision = "review"
    else:
        decision = "block"
    return {"chance": chance, "decision": decision}
