# NOTES
# joblib.load = reads the saved model from model.joblib (no retraining)
# model is loaded ONCE, when the service starts, not on every request
# /health = a tiny counter that proves the model loaded and shows the clue order
# Run with: python -m uvicorn app:app --reload
# joblib.dump(model, "model.joblib") = saves the model into a file (put the cooked meal in the freezer)
# model.joblib = the saved file (the frozen box)
# joblib.load("model.joblib") = reads the file back into a working model (reheat the box)
# train.py does dump once (slow). app.py does load when the service starts (fast, no retraining)

#NEW CODE AND NOTES
# Payment = the form for one incoming payment: 9 boxes in the model's clue order
# float = a number, str = text (words)
# a box with only a type is REQUIRED: if it is missing, the service answers 422
# a box ending in "| None = None" is OPTIONAL: if left out, it holds None (nothing here)
# /check_form is a TEMPORARY test counter: it repeats the form back, no model yet

#New code and note again (/score)
# /score, step 1 of 2: the model gives the fraud chance (the lines 0.03 / 0.50 come next)
# payment.model_dump() -> dictionary -> one-row table in the model's column order
# num_cols: numbers -> float, so a left-out box becomes a blank
# word_cols: words -> category, a menu of words, as in train.py
# predict_proba(row)[:, 1] = fraud chance of each row; [0] takes the single number

#Last is to decide
# the two flag lines live in ONE place, so changing them later means editing only here
# REVIEW_LINE = from this chance up, a human should look (0.03, chosen on the M5 mock exam)
# BLOCK_LINE = from this chance up, stop the payment (0.50)
# chance below REVIEW_LINE -> approve; from REVIEW_LINE up to BLOCK_LINE -> review; otherwise block
# float(...) turns the model's number into a plain Python number

import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd

app = FastAPI()
model = joblib.load("model.joblib")
REVIEW_LINE = 0.03
BLOCK_LINE = 0.50

class Payment(BaseModel):
    TransactionAmt: float
    C1: float
    C2: float
    D1: float | None = None
    D2: float | None = None
    card6: str| None = None
    ProductCD: str
    P_emaildomain: str | None = None
    card4: str | None = None

@app.get("/health")
def health():
    return {"status": "ok", "clues": model.feature_name_}


@app.post("/score")
def score(payment: Payment):
    row = pd.DataFrame([payment.model_dump()])[model.feature_name_]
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
        