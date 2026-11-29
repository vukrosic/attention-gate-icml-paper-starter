# How much of the standard switch's per-token value is set by the current word? Usage: python3 analysis/gate_by_word.py runs/g_x_L4d32.npy
import sys, numpy as np
g = np.load(sys.argv[1]); gp = np.load(sys.argv[1].replace('.npy', '_pos.npy'))  # (L, 1024) mean per word, (L, B, T) mean over channels per position
va = np.fromfile('data/val.bin', dtype=np.uint16); rng = np.random.default_rng(123); T = gp.shape[2]
i = rng.integers(0, len(va) - T - 1, 256); vx = np.stack([va[j:j + T] for j in i]).astype(np.int64)  # same val set as train.py
for l in range(gp.shape[0]):
    x = gp[l].reshape(-1); pred = g[l][vx.reshape(-1)]
    print(f'layer {l}: gate mean {x.mean():.3f}, std over tokens {x.std():.3f}, share explained by the word {1 - ((x - pred) ** 2).mean() / x.var():.2f}, by the position {1 - ((gp[l] - gp[l].mean(0, keepdims=True)) ** 2).mean() / x.var():.2f}')
# held out: per-word mean from the first 128 sequences, scored on the other 128 (words unseen in the first half use the layer mean)
for l in range(gp.shape[0]):
    a_, b_ = gp[l][:128].reshape(-1), gp[l][128:].reshape(-1); ta, tb = vx[:128].reshape(-1), vx[128:].reshape(-1)
    n = np.bincount(ta, minlength=1024); mu = np.where(n > 0, np.bincount(ta, weights=a_, minlength=1024) / np.maximum(n, 1), a_.mean())
    print(f'layer {l}: held-out share explained by the word {1 - ((b_ - mu[tb]) ** 2).mean() / b_.var():.2f}')
