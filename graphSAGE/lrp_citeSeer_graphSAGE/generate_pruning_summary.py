#!/usr/bin/env python3
import pandas as pd


def main():
    df = pd.read_csv('pruning_metrics.csv')
    # desired percentages
    pct_list = list(range(10, 81, 10))
    ratios = [p / 100.0 for p in pct_list]

    rows = []
    for p, r in zip(pct_list, ratios):
        # find closest ratio in df
        idx = (df['ratio'] - r).abs().idxmin()
        found_ratio = df.loc[idx, 'ratio']
        acc = df.loc[idx, 'accuracy']
        rows.append({'pruning_percentage': p, 'ratio_in_file': found_ratio, 'accuracy': acc})

    out = pd.DataFrame(rows)
    out.to_csv('pruning_summary_10_80.csv', index=False)
    print('Wrote pruning_summary_10_80.csv')


if __name__ == '__main__':
    main()
