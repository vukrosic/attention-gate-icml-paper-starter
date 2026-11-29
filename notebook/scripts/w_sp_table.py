# Per-layer fit  logit v_l = a_l + b_l*W + c_l*start  on a learned table, then a frozen (L, V) table from the fit.
# usage: w_sp_table.py runs/wv_X.npy out.npy [mult]  (mult scales the fitted slopes around the layer mean)
import numpy as np, sys
S = np.load('runs/word_stats.npz'); W = S['uni_ce'] - S['big_ce']; nv = S['nv']; sp = S['space'].astype(float)
W = np.where(nv >= 20, W, np.median(W[nv >= 20])); ok = (S['cnt'] >= 200) & (nv >= 20)
t = np.load(sys.argv[1]).clip(1e-3, 1 - 1e-3); y = np.log(t / (1 - t)); k = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
X = np.stack([np.ones_like(W), W, sp], 1); out = []
for l in range(len(t)):
    c, *_ = np.linalg.lstsq(X[ok], y[l][ok], rcond=None); p = X @ c; r2 = 1 - ((y[l][ok] - p[ok]) ** 2).sum() / ((y[l][ok] - y[l][ok].mean()) ** 2).sum()
    p = p.mean() + k * (p - p.mean()); out.append(1 / (1 + np.exp(-p)))
    print('layer %d  a %+.2f  b(W) %+.2f  c(start) %+.2f  R2 %.2f' % (l, c[0], c[1], c[2], r2))
np.save(sys.argv[2], np.stack(out).astype(np.float32))
