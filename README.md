# Card fraud detection

![tests](https://github.com/falditan21/fraud-detection/actions/workflows/tests.yml/badge.svg)

Flags suspicious card payments, picks the flag line by cost, shows which clues pushed a payment's score, serves the model as a tested API (FastAPI + pytest + GitHub Actions), and writes case notes for human reviewers with a local LLM.

## Data

[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) from Kaggle: 590,540 payments, about 3.5% fraud. The data is not included in this repository.

## Method

- **Time-based split:** the older 80% of payments (472,432) for training, the newest 20% (118,108) for testing. No shuffling, so the model never learns from the future.
- **390 clues:** 51 columns from the payment file (amount, card, address, email, `C`, `D` and `M` columns) and the 339 `V` columns that the data provider (Vesta) engineered.
- **Model:** LightGBM (500 trees, learning rate 0.05, 63 leaves, seed 42). Category lists are built from the older rows only.

## Results: ranking fraud (test set)

PR-AUC measures whether real frauds are ranked near the top (1 is perfect).

| Model | PR-AUC |
|---|---|
| Random guessing | 0.034 |
| Logistic regression, 5 clues | 0.066 |
| LightGBM, 5 clues | 0.279 |
| LightGBM, 9 clues | 0.387 |
| LightGBM, 51 clues | 0.477 |
| **LightGBM, 390 clues, bigger settings (current model)** | **0.518** |

The last three models were each scored on the test set, so 0.518 is the third of those looks. Each change was first accepted on the validation slice.

## How the clues were chosen

The validation slice is the latest 20% of the training data (94,487 payments, 3,704 frauds). Models here are fitted on the earlier part only. Validation and test cover different periods, so compare numbers within one table only.

| Clues | PR-AUC (validation) |
|---|---|
| 5 | 0.271 |
| 7 (+ `card6`, `ProductCD`) | 0.413 |
| 9 (+ `P_emaildomain`, `card4`) | 0.442 |
| 17 (+ card and address) | 0.492 |
| 29 (+ `C3` to `C14`) | 0.556 |
| 42 (+ `D3` to `D15`) | 0.570 |
| 51 (+ `M1` to `M9`) | 0.588 |

Each row keeps the clues above it, so a group's gain depends on the order (`more_clues.py`).

Then the `V` columns and bigger settings were tried together. The bar, set before the run, was 0.608:

| Clues | 200 trees, 0.1, 31 leaves | 500 trees, 0.05, 63 leaves |
|---|---|---|
| 51 | 0.588 | 0.613 |
| 390 | 0.602 | **0.639** |

**Card history (not used).** `card_memory.py` works out facts from the earlier payments of the same card, and `try_memory.py` compares the model with and without them. It moved 9 clues from 0.442 to 0.446 and 51 clues from 0.588 to 0.591, short of the 0.01 bar. "Same card" is a guess, because the data is anonymised.

## If only a few payments can be reviewed

Payments are ranked from riskiest to safest, and only the top share is reviewed (validation slice, **earlier 9-clue model**).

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
| Flag at 0.03, 9-clue model | 242,690 |
| Flag at 0.03, current model | **172,015** (about 58% cheaper than flagging nobody) |

The current model catches 2,901 frauds and misses 1,163 (recall 0.71), with 11,143 false alarms (precision 0.21). It flags 11.9% of payments.

## Why did a payment get its score?

LightGBM's built-in SHAP values (`pred_contrib=True`) split one payment's score into a push from each clue. These two examples come from the **earlier 9-clue model**.

| Example (test set) | Fraud chance | Main pushes |
|---|---|---|
| Flagged, really fraud | 5.5% | `ProductCD` = C and `C1` towards fraud; `D1` towards normal |
| Not flagged, not fraud | 0.09% | email domain `hotmail.fr` strongly towards normal |

SHAP shows what the model relied on. It does not prove why a fraud happened.

## Scoring service (FastAPI)

`app.py` loads the saved model (`model.joblib`, made by `train.py`) once at start-up and answers one payment at a time.

- `GET /health`: checks that the service is running and lists the 390 clues in the model's order.
- `POST /score`: takes one payment as JSON and returns its fraud chance and a decision:

| Fraud chance | Decision |
|---|---|
| below 0.03 | `approve` |
| 0.03 to below 0.50 | `review` (a person checks it) |
| 0.50 and above | `block` |

The 0.03 line comes from the cost test. The 0.50 block line is a policy choice, because the cost of refusing a real customer is not in the cost model. On the test set, 0.50 blocks 1,590 payments (1.3%): 82% are real fraud and 292 are real customers.

`TransactionAmt`, `C1`, `C2` and `ProductCD` are required. The other 386 clues are optional, and a missing one is treated as blank. The service builds its request form from the model's own list of clue names.

Example request:

```json
{"TransactionAmt": 100, "C1": 15, "C2": 15, "ProductCD": "C"}
```

Answer:

```json
{"chance": 0.2102, "decision": "review"}
```

A payment that leaves out a required clue gets a `422` error, not a crash.

## Case notes for review payments (local LLM)

The results in this section come from the **earlier 9-clue model** and were not rerun with the current one.

`notes_30.py` writes a two-sentence note for the person who checks a `review` payment. The model and SHAP supply the facts (chance and the 3 biggest pushes), and Gemma 4, run locally with Ollama, only turns them into sentences. No account or API key is needed.

Example note:

> The fraud chance is 3.1%, and the system's decision is review. Clues pushed towards fraud include ProductCD = C, while clues pushed towards normal are C1 = 1 and card6 = debit.

I tested it on 30 payments picked at random (seed 42) from the 21,588 test payments marked `review`:

- **Hand check, first run:** 1 of 30 notes (3.3%) was wrong: it left out a clue (`D2` = blank). In all 30, the chance, decision and direction of each listed clue were right, and nothing was made up.
- **Fix:** if a note is missing a clue name, the script replaces it with a plain note built by code.
- **Second run:** 1 of 30 notes was replaced by that template.

The automatic check only looks for clue names. It would not catch a wrong value, a clue on the wrong side or an added claim. 30 notes from one model and one prompt are a small sample.

## Several time windows

These rounds use the **earlier 9-clue model**. Each round retrains on the past and scores the next stretch (same clues, settings and 0.03 line). Run with `python windows.py`.

| Learns from | Tested on | PR-AUC | Fraud rate | Frauds caught | Payments flagged |
|---|---|---|---|---|---|
| first 50% | 50–60% | 0.387 | 0.035 | 65% | 18% |
| first 60% | 60–70% | 0.472 | 0.043 | 75% | 20% |
| first 70% | 70–80% | 0.437 | 0.035 | 71% | 18% |
| first 80% | 80–100% | 0.387 | 0.034 | 70% | 20% |

PR-AUC ranges from 0.39 to 0.47 and stays about 11 to 12 times the fraud rate. The 60–70% and 70–80% windows overlap the validation slice (64–80%) used to check the clues and settings and to choose the 0.03 line, so they are not fully independent. The last row catches more than the 65% reported for the 0.03 line because it learns from more data.

## Replay and speed test
Run with `python replay.py` while the service is running.

All 118,108 test payments were sent through the running `/score` service in time order, with all 390 clues.

| Decision | Genuine | Fraud |
|---|---|---|
| approve | 102,901 | 1,163 |
| review | 10,851 | 1,603 |
| block | 292 | 1,298 |

- Same result as the offline test: 2,901 frauds caught (71%), 11,143 false alarms.
- Block decisions: 82% were fraud.
- Review cases per day (40 full days): median 307, range 179 to 486. The 9-clue model gave a median of 508.
- Share of frauds caught by week ranged from 0.64 to 0.75, with no downward trend. The period is short and the last week is partial.
- Latency (same payment, 100 requests, service and client on one laptop), one run: median 23.2 ms, 95th percentile 25.0 ms. The 9-clue service had a median of 4.2 to 6.9 ms. Network delay is not included.

## Tests and CI

`test_app.py` holds 6 tests (pytest + FastAPI `TestClient`):

1. `/health` answers `ok` and lists 390 clues.
2. A payment with only the 4 required clues gets a valid decision and a chance between 0 and 1.
3. A payment without `TransactionAmt` gets `422`.
4. A word the model never saw (`ProductCD` = `Z`) still gets a score.
5. A risky payment (`C1` = 15, `C2` = 15, `ProductCD` = `C`) gets a higher chance than a safe one.
6. A payment with some optional clues, numbers and words, is accepted.

GitHub Actions (`.github/workflows/tests.yml`) runs these tests on a fresh Linux computer after every push. The badge at the top shows the latest result.

## Limitations

- About 12% of test payments are flagged, still too many for a small review team.
- The costs 100 and 5 are assumptions, so the best line would change with real costs.
- Three models were scored on the test set, and early clue choices used it too, so 0.518 may be a little optimistic.
- The `C`, `D`, `M` and `V` columns are anonymised. A real system would have to compute them at the moment of payment, and this project cannot show how.
- A request with only the 4 required clues is much less reliable: an ordinary-looking one (`C1` = 1, `C2` = 1, `ProductCD` = `W`, amount 100) scores 0.045 and goes to `review`. The test results assume all available clues are sent.
- A misspelled clue name is ignored, and a word the model never saw is treated like a blank.
- The 0.50 block line is not chosen by cost.
- Case notes are made by a separate script, not by the `/score` service.

## How to run

1. `python -m pip install -r requirements.txt`
2. Run the tests (no data needed): `python -m pytest`
3. Start the service: `python -m uvicorn app:app`, then open `http://127.0.0.1:8000/docs` to try `/score`.
4. To retrain or rerun the notebooks: put `train_transaction.csv` in a folder named `data/`, then run `python train.py` or `python -m jupyter lab` and run the notebooks in `notebooks/` in number order.
5. To write case notes: install [Ollama](https://ollama.com), run `ollama pull gemma4:e4b`, then `python notes_30.py` (needs the data file).
