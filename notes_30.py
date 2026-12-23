"""Case notes for 30 review payments, written by a local LLM (Gemma 4 through Ollama)."""
# Run with: python notes_30.py   (needs data/train_transaction.csv and Ollama running)

import httpx
import pandas as pd
from app import model, REVIEW_LINE, BLOCK_LINE

df = pd.read_csv("data/train_transaction.csv")
df = df.sort_values("TransactionDT")
# Same newest 20% of payments as the test set.
test = df.iloc[int(len(df)*0.8):]

rows = test[model.feature_name_].copy()
num_cols = ["TransactionAmt", "C1", "C2", "D1", "D2"]
word_cols = ["card6", "ProductCD", "P_emaildomain", "card4"]
rows[num_cols] = rows[num_cols].astype("float")
rows[word_cols] = rows[word_cols].astype("category")
chances = pd.Series(model.predict_proba(rows)[:, 1], index=rows.index)

# Seed 42: the same 30 review payments every run.
is_review = (chances >= REVIEW_LINE) & (chances < BLOCK_LINE)
picked = rows[is_review].sample(30, random_state=42)
print("review payments:", is_review.sum(), "| picked:", len(picked))

def describe(names, payment):
    words = []
    for name in names:
        value = payment[name]
        if pd.isna(value):
            value = "blank"
        elif name in num_cols:
            value = f"{value:g}"
        words.append(f"{name} = {value}")
    return ", ".join(words) or "none"

def size(name):
    return abs(pushes[name])

templates = 0

with open("case_notes_v2.txt", "w", encoding="utf-8") as file:
    for number in range(30):
        row = picked.iloc[[number]]
        payment = row.iloc[0]
        chance = chances[row.index[0]]
        pushes = dict(zip(model.feature_name_, model.predict(row, pred_contrib=True)[0]))
        top = sorted(pushes, key=size, reverse=True)[:3]

        towards_fraud = []
        towards_normal = []
        for name in top:
            if pushes[name] > 0:
                towards_fraud.append(name)
            else:
                towards_normal.append(name)

        facts = f"""Fraud chance: {chance:.1%}
Decision: review
Pushed towards fraud: {describe(towards_fraud, payment)}
Pushed towards normal: {describe(towards_normal, payment)}"""

        # The model supplies the facts; the LLM only puts them into sentences.
        prompt = f"""Write a case note of exactly 2 sentences for a human fraud reviewer.
Sentence 1 must state the fraud chance and the system's decision.
Sentence 2 must state which clues pushed towards fraud and which towards normal.
The reviewer has not decided anything yet.
Use only the facts below. Do not invent anything or guess what a clue means.
Do not describe the fraud chance as low, high or anything else. State only the number.

{facts}
"""
        body = {"model": "gemma4:e4b", "messages": [{"role": "user", "content": prompt}], "think": False, "stream": False}
        note = "NO NOTE (Gemma failed 3 times)"
        for attempt in range(3):
            try:
                reply = httpx.post("http://127.0.0.1:11434/api/chat", json=body, timeout=120, trust_env=False)
                note = reply.json()["message"]["content"]
                break
            except (httpx.HTTPError, KeyError):
                print("  Gemma failed, trying again")

        # Fall back to a fixed template if the note leaves out a clue name.
        clean = note.replace("\\", "")
        missing = []
        for name in top:
            if name not in clean:
                missing.append(name)

        source = "GEMMA"
        if missing:
            source = "TEMPLATE"
            templates = templates + 1
            note = f"Fraud chance is {chance:.1%} and the decision is review. Towards fraud: {describe(towards_fraud, payment)}. Towards normal: {describe(towards_normal, payment)}."
            print("  missing", missing)

        file.write(f"===== NOTE {number + 1} =====\n{facts}\n\n{source}: {note}\n\n")
        print("done", number + 1, "of 30")

print("templates used:", templates)