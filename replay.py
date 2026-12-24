# Replays the test payments (latest 20%) through the running /score service.
# Start the service first: python -m uvicorn app:app --no-access-log
# Needs data/train_transaction.csv from Kaggle (IEEE-CIS Fraud Detection).

import time

import httpx
import pandas as pd

URL = "http://127.0.0.1:8000/score"
CLUES = ["TransactionAmt", "C1", "C2", "D1", "D2", "card6", "ProductCD", "P_emaildomain", "card4"]

df = pd.read_csv("data/train_transaction.csv", usecols=CLUES + ["TransactionDT", "isFraud"])
df = df.sort_values("TransactionDT")
test = df.iloc[int(len(df) * 0.8):]

# The service expects missing values as null, not NaN
payments = test[CLUES].astype(object).where(test[CLUES].notna(), None).to_dict(orient="records")

client = httpx.Client(trust_env=False)

# Latency: the same payment 100 times over one connection
times = []
for _ in range(100):
    start = time.perf_counter()
    client.post(URL, json=payments[0]).raise_for_status()
    times.append((time.perf_counter() - start) * 1000)
times.sort()
print(f"latency ms: median {times[49]:.1f}, 95th percentile {times[94]:.1f}")

# Replay every test payment in time order
decisions = []
for number, payment in enumerate(payments):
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
