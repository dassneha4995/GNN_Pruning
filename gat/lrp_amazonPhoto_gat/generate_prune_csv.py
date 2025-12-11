import os
import json
import argparse
import pandas as pd


def main(args):
    output_dir = args.output_dir
    summary_path = os.path.join(output_dir, 'prune_summary.json')
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"prune_summary.json not found in {output_dir}. Run `prune_features.py` first.")

    with open(summary_path, 'r') as f:
        summary = json.load(f)

    rows = []
    # expected keys like 'prune_10', 'prune_20', ...
    for key, metrics in summary.items():
        if not key.startswith('prune_'):
            continue
        pct = int(key.split('_')[1])
        test_acc = metrics.get('test', {}).get('accuracy')
        val_acc = metrics.get('val', {}).get('accuracy')
        train_acc = metrics.get('train', {}).get('accuracy')
        rows.append({'prune_pct': pct, 'train_accuracy': train_acc, 'val_accuracy': val_acc, 'test_accuracy': test_acc})

    if len(rows) == 0:
        raise RuntimeError('No prune_* entries found in prune_summary.json')

    df = pd.DataFrame(rows)
    df = df.sort_values('prune_pct')
    out_csv = os.path.join(output_dir, 'prune_accuracy_summary.csv')
    df.to_csv(out_csv, index=False)
    print('Wrote', out_csv)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=str, default='gat_outputs')
    args = parser.parse_args()
    main(args)
