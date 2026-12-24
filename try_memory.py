"""Do memory clues help? Compare on the validation slice."""
# Run with: python try_memory.py

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from card_memory import memory_clues

df = pd.read_csv("data/train_transaction.csv")
df = df.sort_values("TransactionDT")
train_data = df.iloc[:int(len(df)*0.8)]  # the test set is not used

# Walk through the payments in time order, so each one sees only its past.
# The card columns together are a guess at "the same card".
cards = train_data[["card1", "card2", "card3", "card5"]].fillna(-1).values.tolist()
times = train_data["TransactionDT"].tolist()
amounts = train_data["TransactionAmt"].tolist()

history = {}
rows = []
for card, time, amount in zip(cards, times, amounts):
    rows.append(memory_clues(history, tuple(card), time, amount))

memory = pd.DataFrame(rows, index=train_data.index)
train_data = train_data.join(memory)

cut = int(len(train_data)*0.8)
fit_data = train_data.iloc[:cut].copy()
mock_data = train_data.iloc[cut:].copy()

now = ["TransactionAmt", "C1", "C2", "D1", "D2", "card6", "ProductCD", "P_emaildomain", "card4"]
extra = (["card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "R_emaildomain"]
         + [f"C{n}" for n in range(3, 15)]
         + [f"D{n}" for n in range(3, 16)]
         + [f"M{n}" for n in range(1, 10)])
mem = list(memory.columns)

words = ["card6", "ProductCD", "P_emaildomain", "card4", "R_emaildomain"] + [f"M{n}" for n in range(1, 10)]
fit_data[words] = fit_data[words].astype("category")
mock_data[words] = mock_data[words].astype("category")

steps = {"9 clues": now, "9 + memory": now + mem,
         "51 clues": now + extra, "51 + memory": now + extra + mem}

for name, clues in steps.items():
    model = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, random_state=42, verbose=-1)
    model.fit(fit_data[clues], fit_data["isFraud"])
    probs = model.predict_proba(mock_data[clues])[:, 1]
    score = average_precision_score(mock_data["isFraud"], probs)
    print(name, "|", len(clues), "clues | PR-AUC:", round(score, 3))
