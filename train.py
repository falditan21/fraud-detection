# Teach the model once, then save it to a file
# Steps 1 to 4 are copied from 05_threshold
# 1. load the payments   2. turn word columns into category
# 3. keep the fit part (older 80% of the training payments)
# 4. fit the model       5. NEW: save it
# The last line shows the size of what it learned from

import joblib
import pandas as pd
from lightgbm import LGBMClassifier

df = pd.read_csv("data/train_transaction.csv")
feature1 = ["ProductCD", "card6", "P_emaildomain", "card4"]

for col in feature1:
    df[col]= df[col].astype("category")

df = df.sort_values("TransactionDT")
train_data = df.iloc[:int(len(df)*0.8)]
fit_data = train_data.iloc[:int(len(train_data)*0.8)]

features = ["TransactionAmt", "C1", "C2", "D1", "D2", "card6", "ProductCD", "P_emaildomain", "card4"]
x_fit = fit_data[features]
y_fit = fit_data["isFraud"]

model_fit = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, random_state=42)
model_fit.fit(x_fit, y_fit)

joblib.dump(model_fit, "model.joblib")
print(f"saved, learned from {x_fit.shape}")