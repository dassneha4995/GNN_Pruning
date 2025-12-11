import os
import json
import csv

PRUNE_DIR = os.path.join('outputs', 'pruning')
INPUT_JSON = os.path.join(PRUNE_DIR, 'pruning_results.json')
OUTPUT_CSV = os.path.join(PRUNE_DIR, 'pruning_accuracy_summary.csv')

os.makedirs(PRUNE_DIR, exist_ok=True)

if not os.path.exists(INPUT_JSON):
    # Create a default CSV with pruning percentages 10..80 and empty accuracy
    rows = []
    for pct in range(10, 81, 10):
        rows.append({'pruning_pct': pct, 'accuracy': ''})
    with open(OUTPUT_CSV, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=['pruning_pct', 'accuracy'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"Pruning results JSON not found. Wrote default summary to {OUTPUT_CSV}")
    raise SystemExit(0)

with open(INPUT_JSON, 'r') as f:
    results = json.load(f)

# results is expected to be a list of dicts with keys: 'ratio' and 'metrics' (metrics contains 'acc')
rows = []
for entry in results:
    ratio = entry.get('ratio')
    metrics = entry.get('metrics', {})
    acc = None
    # metrics could be nested or record per-split; handle common shapes
    if isinstance(metrics, dict):
        # direct metrics dict from eval
        acc = metrics.get('acc')
    if acc is None:
        # try nested
        if isinstance(entry.get('metrics'), dict):
            for v in entry['metrics'].values():
                if isinstance(v, dict) and 'acc' in v:
                    acc = v['acc']
                    break
    rows.append({'pruning_pct': int(ratio * 100) if ratio is not None else None, 'accuracy': acc})

# Sort by pruning_pct
rows = sorted(rows, key=lambda r: (r['pruning_pct'] is None, r['pruning_pct']))

with open(OUTPUT_CSV, 'w', newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=['pruning_pct', 'accuracy'])
    writer.writeheader()
    for r in rows:
        writer.writerow(r)

print(f"Wrote pruning accuracy summary to {OUTPUT_CSV}")
