# Frozen (L, V) volume table from given coefficients:  logit v_l = a_l + b_l*W + c_l*start.
# usage: law_table.py stats.npz out.npy "a0,b0,c0;a1,b1,c1" [shuffle]
import numpy as np, sys
S = np.load(sys.argv[1]); W = S['uni_ce'] - S['big_ce']; nv = S['nv']; sp = S['space'].astype(float)
W = np.where(nv >= 20, W, np.median(W[nv >= 20]))
co = [[float(x) for x in g.split(',')] for g in sys.argv[3].split(';')]
t = np.stack([1 / (1 + np.exp(-(a + b * W + c * sp))) for a, b, c in co]).astype(np.float32)
if len(sys.argv) > 4: t = t[:, np.random.default_rng(0).permutation(t.shape[1])]
t = t[0] if len(t) == 1 else t; np.save(sys.argv[2], t); print('mean', t.mean(-1).round(3), 'min', t.min(-1).round(3), 'max', t.max(-1).round(3))
