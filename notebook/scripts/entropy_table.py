# Fixed attention volume per word from counts alone: words whose next token is predictable get a low volume.
# Writes runs/vol_H.npy (rank of next-token entropy mapped to [lo, hi]) and runs/vol_H_shuf.npy (same values, shuffled over words).
import numpy as np, sys
lo, hi = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1, float(sys.argv[2]) if len(sys.argv) > 2 else 0.9
tr = np.fromfile('data/train.bin', dtype=np.uint16)
nxt = np.zeros((1024, 1024)); np.add.at(nxt, (tr[:-1], tr[1:]), 1)
p = nxt / np.maximum(nxt.sum(1, keepdims=True), 1); H = -(p * np.log(np.where(p > 0, p, 1))).sum(1)
v = lo + (hi - lo) * np.argsort(np.argsort(H)) / 1023
np.save('runs/vol_H.npy', v.astype(np.float32)); np.save('runs/vol_H_shuf.npy', np.random.default_rng(0).permutation(v).astype(np.float32))
print('mean volume', v.mean())
