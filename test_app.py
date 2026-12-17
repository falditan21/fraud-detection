# TestClient = a pretend customer that sends requests straight into app, no uvicorn needed
# from app import app = take the stall (app) from app.py; this also loads model.joblib once
# client.get("/health") = send a GET request to the /health counter
# status_code 200 = OK; response.json() = the reply as a dictionary

#now its for post score
# body = the 4 required boxes only; the 5 optional boxes are left out (they become blanks)
# client.post("/score", json=body) = send the body to /score, like Execute on /docs
# 200 = OK; decision must be one of the three answers; chance must be a probability (0 to 1)

# test missing feature (422)
# body without TransactionAmt = the form is incomplete, so the sender made a mistake
# a 422 is the sender's-fault code; the service must NOT crash with a 500

# test unseen result in feature (200)
# ProductCD "Z" never appeared in training (the model knows C, H, R, S, W)
# the form accepts any text, so this passes the form check; what does the service do next?

# just check if the model is leaning to the right way
# Two payments, same amount, different clues: the risky one has many linked cards (C1, C2 high) and ProductCD "C".
# We pull out only the chance from each answer, then claim risky > safe.
# We compare, not hard-code numbers, so retraining the model later won't break the test.

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_score_required_only():
    body = {"TransactionAmt": 100, "C1": 1, "C2": 1, "ProductCD": "W"}
    response = client.post("/score", json=body)
    assert response.status_code == 200
    assert response.json()["decision"] in ["approve", "review", "block"]
    assert 0 <= response.json()["chance"] <= 1

def test_score_missing_amount():
    body = {"C1": 1, "C2": 1, "ProductCD": "W"}
    response = client.post("/score", json=body)
    assert response.status_code == 422

def test_score_unseen_word():
    body = {"TransactionAmt": 100, "C1": 1, "C2": 1, "ProductCD": "Z"}
    response = client.post("/score", json=body)
    assert response.status_code == 200

def test_score_risky_higher():
    risky = {"TransactionAmt": 100, "C1": 15, "C2": 15, "ProductCD": "C"}
    safe = {"TransactionAmt": 100, "C1": 1, "C2": 1, "ProductCD": "W"}
    risky_chance = client.post("/score", json=risky).json()["chance"]
    safe_chance = client.post("/score", json=safe).json()["chance"]
    assert risky_chance > safe_chance