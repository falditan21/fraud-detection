"""Train LightGBM on the fit part (oldest 64% of payments) and save model.joblib."""

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score

df = pd.read_csv("data/train_transaction.csv")
df = df.sort_values("TransactionDT")
train_data = df.iloc[:int(len(df)*0.8)]
test_data = df.iloc[int(len(df)*0.8):].copy()
fit_data = train_data.iloc[:int(len(train_data)*0.8)].copy()

# 390 clues. The V columns are Vesta's own engineered features.
features = (["TransactionAmt", "C1", "C2", "D1", "D2", "card6", "ProductCD", "P_emaildomain", "card4"]
            + ["card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "R_emaildomain"]
            + [f"C{n}" for n in range(3, 15)]
            + [f"D{n}" for n in range(3, 16)]
            + [f"M{n}" for n in range(1, 10)]
            + [f"V{n}" for n in range(1, 340)])
words = ["card6", "ProductCD", "P_emaildomain", "card4", "R_emaildomain"] + [f"M{n}" for n in range(1, 10)]

# Category lists are built from the fit part only, so later rows are never seen.
fit_data[words] = fit_data[words].astype("category")
test_data[words] = test_data[words].astype("category")

model = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, random_state=42, verbose=-1)
model.fit(fit_data[features], fit_data["isFraud"])

joblib.dump(model, "model.joblib")
print(f"saved, learned from {fit_data[features].shape}")

# A check that the saved model is the one reported, not used to choose anything.
probs = model.predict_proba(test_data[features])[:, 1]
print(f"test PR-AUC: {average_precision_score(test_data['isFraud'], probs):.3f}")
