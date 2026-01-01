import csv
from pathlib import Path

tasks = {}
with Path(__file__).with_name("pairs.csv").open() as f:
    for row in csv.DictReader(f):
        tasks.setdefault(row["task"], []).append(row)

def count(rows, threshold):
    events = [r for r in rows if float(r["delta"]) >= threshold]
    full = sum(int(r["applied"]) == int(r["planned"]) for r in events)
    return full, len(events)

for name, rows in tasks.items():
    print(name, count(rows, 0.15))
all_rows = [r for rows in tasks.values() for r in rows]
for threshold in (0.10, 0.15, 0.20):
    print(threshold, count(all_rows, threshold))
