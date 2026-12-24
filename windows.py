"""Retrain on the past and score the next stretch, in four time windows."""
# Run with: python windows.py

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score

df = pd.read_csv("data/train_transaction.csv")
df = df.sort_values("TransactionDT")

features = ["TransactionAmt", "C1", "C2", "D1", "D2", "card6", "ProductCD", "P_emaildomain", "card4"]
words = ["card6", "ProductCD", "P_emaildomain", "card4"]
# (learn up to, test up to) as shares of all payments, oldest first.
windows = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.0)]

for start, end in windows:
    train_data = df.iloc[:int(len(df)*start)]
    test_data = df.iloc[int(len(df)*start):int(len(df)*end)]

    x_train = train_data[features].copy()
    x_test = test_data[features].copy()
    x_train[words] = x_train[words].astype("category")
    x_test[words] = x_test[words].astype("category")

    model = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, random_state=42, verbose=-1)
    model.fit(x_train, train_data["isFraud"])
    probs = model.predict_proba(x_test)[:, 1]

    fraud = test_data["isFraud"] == 1
    flagged = probs >= 0.03
    print(f"learn first {start:.0%}, test up to {end:.0%}")
    print("  PR-AUC:", round(average_precision_score(fraud, probs), 3), "| fraud rate:", round(fraud.mean(), 3))
    print("  caught:", round((flagged & fraud).sum() / fraud.sum(), 2), "| flagged:", round(flagged.mean(), 2))
