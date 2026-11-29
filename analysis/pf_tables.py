# Parameter-free volume tables v(w) = exp(-k W(w)) from the TRAINING split only (no validation text).
# W(w) = unigram loss - bigram loss of the next token after word w. Counts come from the first 90% of train.bin,
# the losses are averaged on the last 10% (held out from the counts), add-lambda smoothing as in word_stats.py.
# usage: pf_tables.py V data_dir out_prefix   ->  out_prefix_k1.npy, out_prefix_k05.npy, out_prefix_W.npy
import numpy as np, sys
V = int(sys.argv[1]); DD = sys.argv[2]; OUT = sys.argv[3]
tr = np.fromfile(f'{DD}/train.bin', dtype=np.uint16).astype(np.int64); n = int(len(tr) * 0.9); a, h = tr[:n], tr[n:]
cnt = np.bincount(a, minlength=V).astype(float); uni = (cnt + 1) / (cnt.sum() + V)
big = np.bincount(a[:-1] * V + a[1:], minlength=V * V).reshape(V, V).astype(float); lam = 5.0
pb = (big + lam * uni[None]) / (big.sum(1, keepdims=True) + lam)
c, nx = h[:-1], h[1:]; d = -np.log(uni[nx]) + np.log(pb[c, nx])
nv = np.bincount(c, minlength=V).astype(float); W = np.bincount(c, weights=d, minlength=V) / np.maximum(nv, 1)
W = np.where(nv >= 5, W, (W * nv).sum() / nv.sum())  # words seen fewer than 5 times in the held-out part get the token-weighted mean W
np.save(OUT + '_W.npy', W)
for k, nm in [(1.0, 'k1'), (0.5, 'k05')]: np.save(f'{OUT}_{nm}.npy', np.exp(-k * W).clip(1e-3, 1 - 1e-3))
print(f'V={V} tokens {len(tr)} W mean (token-weighted) {(W * nv).sum() / nv.sum():.3f}  words with nv<5: {(nv < 5).sum()}')
