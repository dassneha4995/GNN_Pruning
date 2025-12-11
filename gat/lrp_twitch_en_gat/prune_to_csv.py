import os
import json
import argparse
import csv
from types import SimpleNamespace

def ensure_prune_results(out_dir, checkpoint=None, data_root=None, prune_percents=None, hidden=64, force_cpu=False):
    from prune_features import prune
    args = SimpleNamespace()
    args.checkpoint = checkpoint
    args.data_root = data_root or os.path.join(os.getcwd(), 'Twitch_EN')
    args.out_dir = out_dir
    args.prune_percents = prune_percents
    args.hidden = hidden
    args.force_cpu = force_cpu
    prune(args)


def write_csv_from_results(out_dir, csv_path):
    results_path = os.path.join(out_dir, 'prune_results.json')
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"{results_path} not found. Run pruning first or allow the script to run pruning.")

    with open(results_path, 'r') as f:
        results = json.load(f)

    # results keys are stringified floats like '0.1'
    rows = []
    for k, v in results.items():
        try:
            pct = float(k)
        except Exception:
            # try removing quotes
            pct = float(k)
        acc = v.get('metrics', {}).get('accuracy', None)
        rows.append((pct, acc))

    rows.sort()

    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['prune_percent', 'accuracy'])
        for pct, acc in rows:
            writer.writerow([f"{int(pct*100)}%", acc])

    print('Wrote CSV to', csv_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=str, default='prune_out')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--run-prune', action='store_true', help='Run pruning to generate results if not present')
    parser.add_argument('--force-cpu', action='store_true')
    parser.add_argument('--prune-percents', type=float, nargs='+', default=[0.1*i for i in range(1,9)])
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    results_path = os.path.join(args.out_dir, 'prune_results.json')
    if not os.path.exists(results_path):
        if args.run_prune:
            ensure_prune_results(args.out_dir, checkpoint=args.checkpoint, prune_percents=args.prune_percents, force_cpu=args.force_cpu)
        else:
            raise SystemExit(f"No prune_results.json in '{args.out_dir}'. Re-run with --run-prune to generate (requires checkpoint).")

    csv_path = os.path.join(args.out_dir, 'prune_accuracy.csv')
    write_csv_from_results(args.out_dir, csv_path)
