# Card fraud detection

Flags suspicious card payments, picks the flag line by cost, and shows which clues pushed a payment's score.

## Data

[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) from Kaggle: 590,540 payments, about 3.5% fraud. The data is not included in this repository.

## Method

- **Time-based split:** the older 80% of payments (472,432) for training, the newest 20% (118,108) for testing. No shuffling, so the model never learns from the future.
- **9 clues:** `TransactionAmt`, `C1`, `C2`, `D1`, `D2`, `card6`, `ProductCD`, `P_emaildomain`, `card4`.
- **Model:** LightGBM (200 trees, learning rate 0.1, 31 leaves, seed 42).

## Results: ranking fraud (test set)

PR-AUC measures whether real frauds are ranked near the top (1 is perfect).

| Model | PR-AUC |
|---|---|
| Random guessing | 0.034 |
| Logistic regression, 5 clues | 0.066 |
| LightGBM, 5 clues | 0.279 |
| LightGBM, 9 clues | 0.387 |

## Choosing the flag line by cost

Assumed costs (made up for this project): a missed fraud costs **100**, a false alarm costs **5**.

The line was chosen on a validation slice (the latest 20% of the training data), using a model fitted only on the earlier part (377,945 payments). The test set was then scored with that same model at the chosen line, **0.03**.

| On the test set | Total cost |
|---|---|
| Flag nobody | 406,400 |
| Flag everybody | 570,220 |
| Flag at 0.03 | **242,690** (about 40% cheaper than flagging nobody) |

At 0.03 the model catches 2,648 frauds and misses 1,416 (recall 0.65), with 20,218 false alarms (precision 0.12).

## Why did a payment get its score?

LightGBM's built-in SHAP values (`pred_contrib=True`) split one payment's score into a push from each clue.

| Example (test set) | Fraud chance | Main pushes |
|---|---|---|
| Flagged, really fraud | 5.5% | `ProductCD` = C and `C1` towards fraud; `D1` towards normal |
| Not flagged, not fraud | 0.09% | email domain `hotmail.fr` strongly towards normal |

SHAP shows what the model relied on. It does not prove why a fraud happened.

## Limitations

- About 19% of test payments are flagged, too many to check by hand.
- The costs 100 and 5 are assumptions, so the best line would change with real costs.
- Extra clues were compared using the test set, so 0.387 may be a little optimistic.
- `C` and `D` columns are anonymised, so their real meaning is unknown.

## How to run

1. `python -m pip install -r requirements.txt`
2. Put `train_transaction.csv` in a folder named `data/`.
3. `python -m jupyter lab`, then run the notebooks in `notebooks/` in number order.
