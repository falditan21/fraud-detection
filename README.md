# Card fraud detection

![tests](https://github.com/falditan21/fraud-detection/actions/workflows/tests.yml/badge.svg)

Flags suspicious card payments, picks the flag line by cost, shows which clues pushed a payment's score, serves the model as a tested API (FastAPI + pytest + GitHub Actions), and writes case notes for human reviewers with a local LLM.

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

## Checking on a validation slice

The table above compared clues on the test set. I repeated the comparison on the validation slice (94,487 payments, 3,704 frauds), fitting on the earlier part only.

| Clues | PR-AUC (validation) |
|---|---|
| 5 | 0.271 |
| 7 (+ `card6`, `ProductCD`) | 0.413 |
| 8 (+ `P_emaildomain`) | 0.438 |
| 9 (+ `card4`) | 0.442 |

`card6` and `ProductCD` give almost all of the gain. The gains from the other two are small. Validation and test scores cover different time periods, so compare rows within one table only.

I also tried 4 model settings. PR-AUC ranged from 0.438 to 0.445. My rule was to switch only for a gain of at least 0.01, so the settings stayed the same.

## More clues (experiment)

The deployed model uses 9 clues. `more_clues.py` adds more groups of columns, one group at a time, and scores each on the validation slice. The test set is not used.

| Clues added | Total clues | PR-AUC (validation) |
|---|---|---|
| current model | 9 | 0.442 |
| + card and address (`card1`, `card2`, `card3`, `card5`, `addr1`, `addr2`, `dist1`, `R_emaildomain`) | 17 | 0.492 |
| + `C3` to `C14` | 29 | 0.556 |
| + `D3` to `D15` | 42 | 0.570 |
| + `M1` to `M9` | 51 | 0.588 |

Each row keeps the clues above it, so a group's gain depends on the order. The `C` and `D` columns are anonymised and I cannot check how they were calculated. The deployed service has not been changed.

## Card-history clues (experiment)

`card_memory.py` works out four facts from the earlier payments of the same card: how many there were, how many in the past hour, the usual amount, and the new amount compared with it. `try_memory.py` compares the model with and without them on the validation slice. "Same card" is a guess (`card1`, `card2`, `card3`, `card5` together), because the data is anonymised.

| Clues | Without history | With history |
|---|---|---|
| 9 | 0.442 | 0.446 |
| 51 | 0.588 | 0.591 |

The bar was set before the run: a gain of at least 0.01. These clues did not reach it, so the service does not use them.

## If only a few payments can be reviewed

Payments are ranked from riskiest to safest, and only the top share is reviewed (validation slice).

| Reviewed | Payments | Frauds found | Share of all frauds (capture) | Share of reviewed that are fraud (precision) |
|---|---|---|---|---|
| Top 1% | 944 | 802 | 0.22 | 0.85 |
| Top 2% | 1,889 | 1,274 | 0.34 | 0.67 |
| Top 5% | 4,724 | 1,786 | 0.48 | 0.38 |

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

## Scoring service (FastAPI)

`app.py` loads the saved model (`model.joblib`, made by `train.py`) once at start-up and answers one payment at a time.

- `GET /health`: checks that the service is running and lists the 9 clues in the model's order.
- `POST /score`: takes one payment as JSON and returns its fraud chance and a decision:

| Fraud chance | Decision |
|---|---|
| below 0.03 | `approve` |
| 0.03 to below 0.50 | `review` (a person checks it) |
| 0.50 and above | `block` |

The 0.03 line comes from the cost test. The 0.50 block line is a policy choice, because the cost of refusing a real customer is not in the cost model. On the validation slice, 0.50 blocks 1,332 payments (1.4%): 79% are real fraud and 274 are real customers (0.29% of all payments).

`TransactionAmt`, `C1`, `C2` and `ProductCD` are required. The other 5 clues are optional, because they are often blank in real payments (for example, `D2` is blank in about half of the training payments).

Example request:

```json
{"TransactionAmt": 100, "C1": 15, "C2": 15, "ProductCD": "C"}
```

Answer:

```json
{"chance": 0.3046, "decision": "review"}
```

A payment that leaves out a required clue gets a `422` error, not a crash.

## Case notes for review payments (local LLM)

`notes_30.py` writes a two-sentence note for the person who checks a `review` payment. The model and SHAP supply the facts (chance and the 3 biggest pushes), and Gemma 4, run locally with Ollama, only turns them into sentences. No account or API key is needed.

Example note:

> The fraud chance is 3.1%, and the system's decision is review. Clues pushed towards fraud include ProductCD = C, while clues pushed towards normal are C1 = 1 and card6 = debit.

I tested it on 30 payments picked at random (seed 42) from the 21,588 test payments marked `review`:

- **Hand check, first run:** 1 of 30 notes (3.3%) was wrong: it left out a clue (`D2` = blank). In all 30, the chance, decision and direction of each listed clue were right, and nothing was made up.
- **Fix:** if a note is missing a clue name, the script replaces it with a plain note built by code.
- **Second run:** 1 of 30 notes was replaced by that template.

The automatic check only looks for clue names. It would not catch a wrong value, a clue on the wrong side or an added claim. 30 notes from one model and one prompt are a small sample.

## Several time windows

Each round retrains on the past and scores the next stretch (same clues, settings and 0.03 line). Run with `python windows.py`.

| Learns from | Tested on | PR-AUC | Fraud rate | Frauds caught | Payments flagged |
|---|---|---|---|---|---|
| first 50% | 50–60% | 0.387 | 0.035 | 65% | 18% |
| first 60% | 60–70% | 0.472 | 0.043 | 75% | 20% |
| first 70% | 70–80% | 0.437 | 0.035 | 71% | 18% |
| first 80% | 80–100% | 0.387 | 0.034 | 70% | 20% |

PR-AUC ranges from 0.39 to 0.47 and stays about 11 to 12 times the fraud rate. The 60–70% and 70–80% windows overlap the validation slice (64–80%) used to check the clues and settings and to choose the 0.03 line, so they are not fully independent. The last row catches more than the 65% reported for the 0.03 line because it learns from more data.

## Replay and speed test
Run with `python replay.py` while the service is running.

All 118,108 test payments were sent through the running `/score` service in time order.

| Decision | Genuine | Fraud |
|---|---|---|
| approve | 93,826 | 1,416 |
| review | 19,883 | 1,705 |
| block | 335 | 943 |

- Same result as the offline test: 2,648 frauds caught (65%), 20,218 false alarms.
- Block decisions: 74% were fraud.
- Review cases per day (40 full days): median 508, range 314 to 1,022.
- Share of frauds caught by week ranged from 0.61 to 0.72, with no downward trend. The period is short and the last week is partial.
- Latency (same payment, 100 requests, service and client on one laptop), over three runs: median 4.2 to 6.9 ms, 95th percentile 4.7 to 12.6 ms. Network delay is not included.

## Tests and CI

`test_app.py` holds 5 tests (pytest + FastAPI `TestClient`):

1. `/health` answers `ok`.
2. A payment with only the 4 required clues gets a valid decision and a chance between 0 and 1.
3. A payment without `TransactionAmt` gets `422`.
4. A word the model never saw (`ProductCD` = `Z`) still gets a score.
5. A risky payment (`C1` = 15, `C2` = 15, `ProductCD` = `C`) gets a higher chance than a safe one.

GitHub Actions (`.github/workflows/tests.yml`) runs these tests on a fresh Linux computer after every push. The badge at the top shows the latest result.

## Limitations

- About 19% of test payments are flagged, too many to check by hand.
- The costs 100 and 5 are assumptions, so the best line would change with real costs.
- Extra clues were first compared using the test set, so 0.387 may be a little optimistic.
- `C` and `D` columns are anonymised, so their real meaning is unknown.
- The 0.50 block line is not chosen by cost.
- Case notes are made by a separate script, not by the `/score` service.
- The service accepts any word in the word boxes; a word the model never saw is treated like a blank.

## How to run

1. `python -m pip install -r requirements.txt`
2. Run the tests (no data needed): `python -m pytest`
3. Start the service: `python -m uvicorn app:app`, then open `http://127.0.0.1:8000/docs` to try `/score`.
4. To retrain or rerun the notebooks: put `train_transaction.csv` in a folder named `data/`, then run `python train.py` or `python -m jupyter lab` and run the notebooks in `notebooks/` in number order.
5. To write case notes: install [Ollama](https://ollama.com), run `ollama pull gemma4:e4b`, then `python notes_30.py` (needs the data file).
