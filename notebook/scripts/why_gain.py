# Where does each arm's loss gain sit? Per-word val loss gain over the base, binned by W (how much the word alone predicts the next token).
import numpy as np, sys
tag = sys.argv[1] if len(sys.argv) > 1 else 'why'; arms = sys.argv[2].split(',') if len(sys.argv) > 2 else ['std', 'learn', 'law2']
S = np.load('runs/word_stats.npz'); W = S['uni_ce'] - S['big_ce']; sp = S['space']
b = np.load(f'runs/ce_{tag}_base.npy'); n = np.load(f'runs/ce_{tag}_base_n.npy').astype(float)
ok = n > 0; q = np.quantile(W[ok], np.linspace(0, 1, 9)); bins = np.clip(np.digitize(W, q[1:-1]), 0, 7)
print('W octile:      ' + ' '.join(f'{i:>6d}' for i in range(8)) + '   total')
print('W mid          ' + ' '.join(f'{np.median(W[ok & (bins == i)]):6.2f}' for i in range(8)))
print('token share    ' + ' '.join(f'{n[ok & (bins == i)].sum() / n.sum():6.3f}' for i in range(8)))
print('base loss      ' + ' '.join(f'{(b * n)[ok & (bins == i)].sum() / n[ok & (bins == i)].sum():6.2f}' for i in range(8)))
for a_ in arms:
    c = np.load(f'runs/ce_{tag}_{a_}.npy'); g = np.where(ok, (b - c) * n, 0)
    # gain contribution of each bin to the total mean gain (sums to the total)
    print(f'{a_:<6} contrib  ' + ' '.join(f'{g[bins == i].sum() / n.sum():+6.3f}' for i in range(8)) + f'  {g.sum() / n.sum():+.3f}')
    print(f'{a_:<6} per-tok  ' + ' '.join(f'{g[bins == i].sum() / n[ok & (bins == i)].sum():+6.3f}' for i in range(8)))
    print(f'{a_:<6} start {g[sp].sum() / n.sum():+.3f}  inside {g[~sp].sum() / n.sum():+.3f}   per-tok start {g[sp].sum() / n[sp & ok].sum():+.3f} inside {g[~sp].sum() / n[~sp & ok].sum():+.3f}')
