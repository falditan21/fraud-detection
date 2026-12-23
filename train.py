"""Train LightGBM on the fit part (oldest 64% of payments) and save model.joblib."""

import joblib
import pandas as pd
from lightgbm import LGBMClassifier

df = pd.read_csv("data/train_transaction.csv")
df = df.sort_values("TransactionDT")
train_data = df.iloc[:int(len(df)*0.8)]
fit_data = train_data.iloc[:int(len(train_data)*0.8)]

# Category lists are built from the fit part only, so later rows are never seen.
feature1 = ["ProductCD", "card6", "P_emaildomain", "card4"]
for col in feature1:
    fit_data[col] = fit_data[col].astype("category")

features = ["TransactionAmt", "C1", "C2", "D1", "D2", "card6", "ProductCD", "P_emaildomain", "card4"]
x_fit = fit_data[features]
y_fit = fit_data["isFraud"]

model_fit = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, random_state=42)
model_fit.fit(x_fit, y_fit)

joblib.dump(model_fit, "model.joblib")
print(f"saved, learned from {x_fit.shape}")
