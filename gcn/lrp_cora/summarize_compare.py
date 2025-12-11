import pandas as pd

def main():
    fn = 'compare_pruning_random_vs_lrp_with_stats.csv'
    df = pd.read_csv(fn)
    for c in ['lrp_val_acc','lrp_test_acc','rand_val_mean','rand_test_mean','p_value_val','p_value_test']:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    n = len(df)
    val_wins = (df['lrp_val_acc'] > df['rand_val_mean']).sum()
    test_wins = (df['lrp_test_acc'] > df['rand_test_mean']).sum()
    val_sig = (df['p_value_val'] < 0.05).sum()
    test_sig = (df['p_value_test'] < 0.05).sum()
    val_avg_imp = (df['lrp_val_acc'] - df['rand_val_mean']).mean()
    test_avg_imp = (df['lrp_test_acc'] - df['rand_test_mean']).mean()

    print(f'total rows: {n}')
    print(f'Validation: LRP > random mean in {val_wins}/{n} ({val_wins/n*100:.1f}%)')
    print(f'Test:       LRP > random mean in {test_wins}/{n} ({test_wins/n*100:.1f}%)')
    print(f'Validation: significant (p<0.05) in {val_sig}/{n}')
    print(f'Test:       significant (p<0.05) in {test_sig}/{n}')
    print(f'Average validation improvement (LRP - random mean): {val_avg_imp:.4f}')
    print(f'Average test improvement (LRP - random mean):       {test_avg_imp:.4f}\n')

    if val_sig>0:
        print('Pruning percents where LRP val significantly better (p<0.05):')
        print(df.loc[df['p_value_val']<0.05, ['prune_percent','lrp_val_acc','rand_val_mean','p_value_val']].to_string(index=False))
    if test_sig>0:
        print('\nPruning percents where LRP test significantly better (p<0.05):')
        print(df.loc[df['p_value_test']<0.05, ['prune_percent','lrp_test_acc','rand_test_mean','p_value_test']].to_string(index=False))

if __name__ == '__main__':
    main()
