import json
import numpy as np
import pandas as pd

data = []

with open("problems_data.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        data.append(json.loads(line))

df = pd.DataFrame(data)


df2 = df[["problem_score", "problem_class"]].copy()
df2["problem_class"] = df2["problem_class"].str.lower()


scores_arr = df2["problem_score"].values
labels = df2["problem_class"].values

uniq = np.linspace(scores_arr.min(), scores_arr.max(), 200)

best_acc = 0
best_t1 = best_t2 = None

for t1 in uniq:
    for t2 in uniq:
        if t1 >= t2:
            continue

        preds = np.where(
            scores_arr <= t1, "easy",
            np.where(scores_arr <= t2, "medium", "hard")
        )

        acc = (preds == labels).mean()
        if acc > best_acc:
            best_acc = acc
            best_t1, best_t2 = t1, t2

print("t1:", round(best_t1, 3))
print("t2:", round(best_t2, 3))
print("accuracy:", round(best_acc, 4))
