"""Add groups of extra columns and compare them on the validation slice."""
# Run with: python more_clues.py

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score

df = pd.read_csv("data/train_transaction.csv")
df = df.sort_values("TransactionDT")
train_data = df.iloc[:int(len(df)*0.8)]  # the test set is not used
cut = int(len(train_data)*0.8)
fit_data = train_data.iloc[:cut].copy()
mock_data = train_data.iloc[cut:].copy()

now = ["TransactionAmt", "C1", "C2", "D1", "D2", "card6", "ProductCD", "P_emaildomain", "card4"]
card = ["card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "R_emaildomain"]
c_more = [f"C{n}" for n in range(3, 15)]
d_more = [f"D{n}" for n in range(3, 16)]
m_all = [f"M{n}" for n in range(1, 10)]

words = ["card6", "ProductCD", "P_emaildomain", "card4", "R_emaildomain"] + m_all
fit_data[words] = fit_data[words].astype("category")
mock_data[words] = mock_data[words].astype("category")

# Each list keeps the one before it and adds one group.
steps = {
    "current 9": now,
    "+ card and address": now + card,
    "+ C3 to C14": now + card + c_more,
    "+ D3 to D15": now + card + c_more + d_more,
    "+ M1 to M9": now + card + c_more + d_more + m_all,
}

for name, clues in steps.items():
    model = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, random_state=42, verbose=-1)
    model.fit(fit_data[clues], fit_data["isFraud"])
    probs = model.predict_proba(mock_data[clues])[:, 1]
    score = average_precision_score(mock_data["isFraud"], probs)
    print(name, "|", len(clues), "clues | PR-AUC:", round(score, 3))
