"""Tests for the scoring service. No data files needed."""
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert len(response.json()["clues"]) == 390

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
    # A category never seen in training is treated as blank, not an error.
    body = {"TransactionAmt": 100, "C1": 1, "C2": 1, "ProductCD": "Z"}
    response = client.post("/score", json=body)
    assert response.status_code == 200

def test_score_risky_higher():
    # Compare two payments instead of hard-coding chances, so retraining is safe.
    risky = {"TransactionAmt": 100, "C1": 15, "C2": 15, "ProductCD": "C"}
    safe = {"TransactionAmt": 100, "C1": 1, "C2": 1, "ProductCD": "W"}
    risky_chance = client.post("/score", json=risky).json()["chance"]
    safe_chance = client.post("/score", json=safe).json()["chance"]
    assert risky_chance > safe_chance

def test_score_optional_clue():
    # Optional clues are accepted, both numbers and words.
    body = {"TransactionAmt": 100, "C1": 1, "C2": 1, "ProductCD": "W",
            "V1": 1, "M4": "M2", "R_emaildomain": "gmail.com"}
    response = client.post("/score", json=body)
    assert response.status_code == 200
