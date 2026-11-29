# Logit-lens next-token loss at each layer input (residual read through the tied word table), by W tercile of the current word.
import numpy as np, sys
tag = sys.argv[1] if len(sys.argv) > 1 else 'why'; arms = (sys.argv[2] if len(sys.argv) > 2 else 'base,std,learn,law2').split(',')
va = np.memmap('data/val.bin', dtype=np.uint16, mode='r'); r = np.random.default_rng(123); i = r.integers(0, len(va) - 64 - 1, 256)
x = np.stack([va[j:j + 64].astype(np.int64) for j in i])[:64].reshape(-1)
S = np.load('runs/word_stats.npz'); W = (S['uni_ce'] - S['big_ce'])[x]; q = np.quantile(W, [1 / 3, 2 / 3]); t = np.digitize(W, q)
B = np.load(f'runs/vis_{tag}_base_lce.npy')
for a_ in arms:
    v = np.load(f'runs/vis_{tag}_{a_}_lce.npy'); nx = np.load(f'runs/vis_{tag}_{a_}_next.npy').astype(float)
    print(f'{a_:<6}all   loss', ' '.join(f'{v[l].mean():5.2f}' for l in range(v.shape[0])), '| top1', ' '.join(f'{nx[l].mean():.2f}' for l in range(v.shape[0])))
    if a_ != 'base':
        for k, nm in enumerate(['lowW', 'midW', 'highW']): print(f'{a_:<6}{nm:<6}gain', ' '.join(f'{(B[l] - v[l])[t == k].mean():+5.2f}' for l in range(v.shape[0])))
