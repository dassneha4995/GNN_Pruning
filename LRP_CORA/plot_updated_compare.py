import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('compare_pruning_random_vs_lrp_updated.csv')
sns.set(style='whitegrid')

def plot_panel(x, y_lrp, y_rand, y_rand_std, title, outname):
    plt.figure(figsize=(8,5))
    plt.plot(x, y_lrp, marker='o', color='#2b8cbe', label='LRP')
    plt.plot(x, y_rand, marker='s', color='#f03b20', label='Random mean')
    plt.fill_between(x, y_rand - y_rand_std, y_rand + y_rand_std, color='#f03b20', alpha=0.15)
    plt.xlabel('Pruning percent')
    plt.ylabel(title)
    plt.title(title + ' vs Pruning %')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(outname, dpi=300)
    print('Saved', outname)

plot_panel(df['prune_percent'], df['lrp_val_acc'], df['rand_test_acc_mean'], df['rand_test_acc_std'], 'Validation Accuracy', 'updated_val.png')
plot_panel(df['prune_percent'], df['lrp_test_acc'], df['rand_test_acc_mean'], df['rand_test_acc_std'], 'Test Accuracy', 'updated_test.png')

plt.close('all')
