import csv, sys, collections

path = sys.argv[1] if len(sys.argv) > 1 else "results/answers.csv"

S = {
    "llama3.2:3b": [5, 5, 5, 5, 5, 4, 4, 5, 5, 5],
    "qwen2.5:3b":  [5, 5, 5, 5, 5, 1, 2, 5, 5, 5],
    "phi3:mini":   [5, 5, 5, 5, 5, 1, 5, 5, 5, 5],
}

rows = list(csv.DictReader(open(path, encoding="utf-8")))
fields = list(rows[0].keys())
for r in rows:
    r["quality_1_to_5"] = S[r["model"]][int(r["id"]) - 1]

with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

by = collections.defaultdict(list)
for r in rows:
    by[r["model"]].append(int(r["quality_1_to_5"]))
for m, v in by.items():
    print(f"{m}: avg quality {sum(v)/len(v):.1f}")