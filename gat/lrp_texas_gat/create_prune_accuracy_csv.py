import os
import pandas as pd
import numpy as np
import glob
from importlib import import_module


def find_prune_results():
    # look in current dir and subdirs for prune_results.csv
    matches = glob.glob('**/prune_results.csv', recursive=True)
    return matches[0] if matches else None


def main():
    ratios = [0.1 * i for i in range(1, 9)]  # 0.1 .. 0.8

    prune_csv = find_prune_results()
    out_dir = os.getcwd()

    if prune_csv is None:
        # try to run prune_features.py programmatically
        print('No existing prune_results.csv found — running pruning for ratios 10%-80%...')
        try:
            # import run_pruning from prune_features
            pf = import_module('prune_features')
            # try to auto-detect checkpoint using its internal logic
            # call run_pruning with ratios
            pf.run_pruning(None, ratios)
            prune_csv = find_prune_results()
        except Exception as e:
            print('Failed to run prune_features.py:', e)
            return

    if prune_csv is None:
        print('Could not find or generate prune_results.csv')
        return

    df = pd.read_csv(prune_csv)

    # ensure ratio column present
    if 'ratio' not in df.columns or 'accuracy' not in df.columns:
        print('prune_results.csv missing required columns')
        return

    # Filter for our target ratios (floating comparisons)
    target = {round(r, 6): int(round(r * 100)) for r in ratios}
    df['ratio_rnd'] = df['ratio'].round(6)
    rows = df[df['ratio_rnd'].isin(target.keys())]

    # Map to percentage and accuracy
    summary = []
    for r in ratios:
        rr = round(r, 6)
        match = rows[rows['ratio_rnd'] == rr]
        if not match.empty:
            acc = match.iloc[0]['accuracy']
        else:
            acc = np.nan
        summary.append({'pruning_pct': int(r * 100), 'accuracy': acc})

    out_csv = os.path.join(out_dir, 'prune_accuracy_summary.csv')
    pd.DataFrame(summary).to_csv(out_csv, index=False)
    print('Saved summary CSV to', out_csv)


if __name__ == '__main__':
    main()
