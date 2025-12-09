import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import plotly.express as px
import plotly.io as pio

df = pd.read_csv('compare_pruning_random_vs_lrp_with_stats.csv')

sns.set(style='whitegrid')
palette = sns.color_palette('tab10')

def line_with_band(ax, x, y, mean, std, label_y, label_rand, color_y, color_rand):
    ax.plot(x, y, marker='o', color=color_y, label=label_y, linewidth=2)
    ax.plot(x, mean, marker='s', color=color_rand, label=label_rand, linewidth=1.5)
    ax.fill_between(x, mean-std, mean+std, color=color_rand, alpha=0.18)

fig, axes = plt.subplots(2,1, figsize=(10,8), sharex=True)
x = df['prune_percent']
line_with_band(axes[0], x, df['lrp_val_acc'], df['rand_val_mean'], df['rand_val_std'], 'LRP (val acc)', 'Random mean (val acc)', palette[0], palette[2])
axes[0].set_ylabel('Validation Accuracy')
axes[0].set_title('Validation Accuracy — LRP vs Random')
for xi, pv in zip(x, df['p_value_val']):
    if pv < 0.01:
        axes[0].text(xi, df.loc[df['prune_percent']==xi, 'lrp_val_acc'].values[0]+0.01, '**', ha='center', fontsize=12)
    elif pv < 0.05:
        axes[0].text(xi, df.loc[df['prune_percent']==xi, 'lrp_val_acc'].values[0]+0.01, '*', ha='center', fontsize=10)

line_with_band(axes[1], x, df['lrp_test_acc'], df['rand_test_mean'], df['rand_test_std'], 'LRP (test acc)', 'Random mean (test acc)', palette[1], palette[3])
axes[1].set_ylabel('Test Accuracy')
axes[1].set_xlabel('Pruning percent')
axes[1].set_title('Test Accuracy — LRP vs Random')
for xi, pv in zip(x, df['p_value_test']):
    if pv < 0.01:
        axes[1].text(xi, df.loc[df['prune_percent']==xi, 'lrp_test_acc'].values[0]+0.01, '**', ha='center', fontsize=12)
    elif pv < 0.05:
        axes[1].text(xi, df.loc[df['prune_percent']==xi, 'lrp_test_acc'].values[0]+0.01, '*', ha='center', fontsize=10)

plt.tight_layout()
png = 'fancy_random_vs_lrp.png'
svg = 'fancy_random_vs_lrp.svg'
pdf = 'fancy_random_vs_lrp.pdf'
plt.savefig(png, dpi=300)
plt.savefig(svg)
plt.savefig(pdf)
print('Saved', png, svg, pdf)

# Try interactive HTML via plotly
try:
    fig = px.line(df, x='prune_percent', y=['lrp_val_acc','rand_val_mean','lrp_test_acc','rand_test_mean'], markers=True)
    html_out = 'fancy_random_vs_lrp.html'
    pio.write_html(fig, file=html_out, auto_open=False)
    print('Saved', html_out)
except Exception as e:
    print('Plotly export failed:', e)
