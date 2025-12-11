import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('compare_pruning_random_vs_lrp.csv')

def plot_column(val_col_lrp, val_col_rand_mean, val_col_rand_std, title, outname):
    x = df['prune_percent']
    y_lrp = df[val_col_lrp]
    y_rand = df[val_col_rand_mean]
    y_rand_std = df[val_col_rand_std]

    plt.figure(figsize=(8,5))
    plt.plot(x, y_lrp, marker='o', label='LRP pruning')
    plt.plot(x, y_rand, marker='s', label='Random pruning (mean)')
    plt.fill_between(x, y_rand - y_rand_std, y_rand + y_rand_std, color='gray', alpha=0.2)
    plt.xlabel('Pruning percent')
    plt.ylabel('Accuracy')
    plt.title(title)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    plt.savefig(outname, dpi=200)
    print('Saved', outname)

plot_column('lrp_val_acc', 'rand_val_acc_mean', 'rand_val_acc_std', 'Validation Accuracy vs Pruning %', 'random_vs_lrp_val.png')
plot_column('lrp_test_acc', 'rand_test_acc_mean', 'rand_test_acc_std', 'Test Accuracy vs Pruning %', 'random_vs_lrp_test.png')

plt.close('all')
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

csvp = 'compare_pruning_random_vs_lrp.csv'
if not os.path.exists(csvp):
    raise SystemExit(f'CSV not found: {csvp}')

df = pd.read_csv(csvp)
sns.set(style='whitegrid')

def save_val_plot(df, out='random_vs_lrp_val_better.png'):
    x = df['prune_percent']
    plt.figure(figsize=(9,6), dpi=200)
    plt.plot(x, df['lrp_val_acc'], '-o', label='LRP val', color='#1f77b4')
    plt.errorbar(x, df['rand_val_acc_mean'], yerr=df['rand_val_acc_std'], fmt='--s', label='Random val (mean±std)', color='#ff7f0e')
    plt.xlabel('Prune percent')
    plt.ylabel('Validation accuracy')
    plt.ylim(0,1)
    plt.title('LRP vs Random pruning (validation)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out)

def save_test_plot(df, out='random_vs_lrp_test_better.png'):
    x = df['prune_percent']
    plt.figure(figsize=(9,6), dpi=200)
    plt.plot(x, df['lrp_test_acc'], '-o', label='LRP test', color='#2ca02c')
    plt.errorbar(x, df['rand_test_acc_mean'], yerr=df['rand_test_acc_std'], fmt='--s', label='Random test (mean±std)', color='#d62728')
    plt.xlabel('Prune percent')
    plt.ylabel('Test accuracy')
    plt.ylim(0,1)
    plt.title('LRP vs Random pruning (test)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out)

save_val_plot(df)
save_test_plot(df)
print('Saved improved plots')
