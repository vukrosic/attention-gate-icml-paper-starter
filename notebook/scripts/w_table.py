# Volume table from the law  logit v = a - b*W,  W = unigram CE - bigram CE of the next token given the current word.
# usage: w_table.py a b out.npy [shuffle]
import numpy as np, sys
S = np.load('runs/word_stats.npz'); W = S['uni_ce'] - S['big_ce']; nv = S['nv']
W = np.where(nv >= 20, W, np.median(W[nv >= 20]))  # rare words: median
a, b = float(sys.argv[1]), float(sys.argv[2]); v = 1 / (1 + np.exp(-(a - b * W)))
if len(sys.argv) > 4: v = np.random.default_rng(0).permutation(v)
np.save(sys.argv[3], v.astype(np.float32)); print('mean %.3f min %.3f max %.3f' % (v.mean(), v.min(), v.max()))
