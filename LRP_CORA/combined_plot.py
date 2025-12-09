import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('compare_pruning_random_vs_lrp.csv')

plt.figure(figsize=(9,6))

# Plot Validation
plt.subplot(2,1,1)
x = df['prune_percent']
plt.plot(x, df['lrp_val_acc'], marker='o', label='LRP - val')
plt.plot(x, df['rand_val_acc_mean'], marker='s', label='Random mean - val')
plt.fill_between(x, df['rand_val_acc_mean'] - df['rand_val_acc_std'], df['rand_val_acc_mean'] + df['rand_val_acc_std'], color='gray', alpha=0.25)
plt.ylabel('Validation Accuracy')
plt.title('Validation Accuracy vs Pruning % (LRP vs Random)')
plt.grid(alpha=0.4, linestyle='--')
plt.legend()

# Plot Test
plt.subplot(2,1,2)
plt.plot(x, df['lrp_test_acc'], marker='o', label='LRP - test')
plt.plot(x, df['rand_test_acc_mean'], marker='s', label='Random mean - test')
plt.fill_between(x, df['rand_test_acc_mean'] - df['rand_test_acc_std'], df['rand_test_acc_mean'] + df['rand_test_acc_std'], color='gray', alpha=0.25)
plt.xlabel('Pruning percent')
plt.ylabel('Test Accuracy')
plt.title('Test Accuracy vs Pruning % (LRP vs Random)')
plt.grid(alpha=0.4, linestyle='--')
plt.legend()

plt.tight_layout()
out = 'random_vs_lrp_combined.png'
plt.savefig(out, dpi=300)
print('Saved', out)
