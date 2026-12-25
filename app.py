"""Fraud scoring service: returns a fraud chance and approve / review / block."""
# Run with: python -m uvicorn app:app

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import create_model

app = FastAPI()
model = joblib.load("model.joblib")
# Below REVIEW_LINE: approve. From BLOCK_LINE up: block. In between: human review.
# 0.03 was chosen by cost on a validation slice; 0.50 is a policy choice.
REVIEW_LINE = 0.03
BLOCK_LINE = 0.50

# The model knows its own clue names. These ones hold words; the rest hold numbers.
WORDS = ["card6", "ProductCD", "P_emaildomain", "card4", "R_emaildomain"] + [f"M{n}" for n in range(1, 10)]
NUMBERS = [name for name in model.feature_name_ if name not in WORDS]
REQUIRED = ["TransactionAmt", "C1", "C2", "ProductCD"]

# Build the request form from those names: 4 required fields, all others optional.
fields = {}
for name in model.feature_name_:
    kind = str if name in WORDS else float
    if name in REQUIRED:
        fields[name] = (kind, ...)
    else:
        fields[name] = (kind | None, None)
Payment = create_model("Payment", **fields)


@app.get("/health")
def health():
    return {"status": "ok", "clues": model.feature_name_}


@app.post("/score")
def score(payment: Payment):
    values = payment.model_dump()
    # A missing number must become NaN and words must be categories, as in training.
    numbers = pd.DataFrame(np.array([[values[n] for n in NUMBERS]], dtype="float"), columns=NUMBERS)
    words = pd.DataFrame({n: pd.Categorical([values[n]]) for n in WORDS})
    row = pd.concat([numbers, words], axis=1)[model.feature_name_]
    chance = float(model.predict_proba(row)[:, 1][0])
    if chance < REVIEW_LINE:
        decision = "approve"
    elif chance < BLOCK_LINE:
        decision = "review"
    else:
        decision = "block"
    return {"chance": chance, "decision": decision}
