# Replays the test payments (latest 20%) through the running /score service.
# Start the service first: python -m uvicorn app:app --no-access-log
# Needs data/train_transaction.csv from Kaggle (IEEE-CIS Fraud Detection).

import time

import httpx
import joblib
import pandas as pd

URL = "http://127.0.0.1:8000/score"
CLUES = joblib.load("model.joblib").feature_name_

df = pd.read_csv("data/train_transaction.csv", usecols=CLUES + ["TransactionDT", "isFraud"])
df = df.sort_values("TransactionDT")
test = df.iloc[int(len(df) * 0.8):]


def payments():
    # One block of 1,000 at a time, so memory stays small with 390 clues.
    for start in range(0, len(test), 1000):
        block = test.iloc[start:start + 1000][CLUES]
        # The service expects missing values as null, not NaN
        yield from block.astype(object).where(block.notna(), None).to_dict(orient="records")


client = httpx.Client(trust_env=False)

# Latency: the same payment 100 times over one connection
first = next(payments())
times = []
for _ in range(100):
    start = time.perf_counter()
    client.post(URL, json=first).raise_for_status()
    times.append((time.perf_counter() - start) * 1000)
times.sort()
print(f"latency ms: median {times[49]:.1f}, 95th percentile {times[94]:.1f}")

# Replay every test payment in time order
decisions = []
for number, payment in enumerate(payments()):
    reply = client.post(URL, json=payment)
    reply.raise_for_status()
    decisions.append(reply.json()["decision"])
    if number % 10000 == 0:
        print("sent", number)

result = test[["TransactionDT", "isFraud"]].copy()
result["decision"] = decisions
result["day"] = result["TransactionDT"] // 86400
result["week"] = result["day"] // 7

print(pd.crosstab(result["decision"], result["isFraud"]))

# First and last day are dropped because they may be partial
per_day = result[result["decision"] == "review"].groupby("day").size().iloc[1:-1]
print("full days:", len(per_day))
print("review cases per day: median", per_day.median(), "min", per_day.min(), "max", per_day.max())

frauds = result[result["isFraud"] == 1].copy()
frauds["caught"] = frauds["decision"] != "approve"
print("frauds:", len(frauds), "share caught:", round(frauds["caught"].mean(), 4))
print(frauds.groupby("week")["caught"].agg(["count", "mean"]))
