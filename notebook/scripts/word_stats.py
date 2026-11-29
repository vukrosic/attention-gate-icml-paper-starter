# Per-word statistics from the training data (vocab 1024), saved to runs/word_stats.npz.
# Smoothed n-gram cross-entropies are measured on val, so rare words do not get fake low entropies.
import numpy as np, sys
from tokenizers import Tokenizer
# usage: word_stats.py [V data_dir out.npz]; default vocab 1024, data/, runs/word_stats.npz
V = int(sys.argv[1]) if len(sys.argv) > 1 else 1024; DD = sys.argv[2] if len(sys.argv) > 2 else 'data'; OUT = sys.argv[3] if len(sys.argv) > 3 else 'runs/word_stats.npz'
tk = Tokenizer.from_file('data/tokenizer.json' if V == 1024 else 'data/v4096/tokenizer.json')
tr = np.fromfile(f'{DD}/train.bin', dtype=np.uint16).astype(np.int64); va = np.fromfile(f'{DD}/val.bin', dtype=np.uint16).astype(np.int64)
cnt = np.bincount(tr, minlength=V).astype(float)
uni = (cnt + 1) / (cnt.sum() + V)
big = np.bincount(tr[:-1] * V + tr[1:], minlength=V * V).reshape(V, V).astype(float)
lam = 5.0  # add-lambda*unigram smoothing for the bigram
pb = (big + lam * uni[None]) / (big.sum(1, keepdims=True) + lam)
# trigram (prev, cur) -> next, hashed counts with backoff to the smoothed bigram
t3 = tr[:5_000_000]; key = t3[:-2] * V + t3[1:-1]  # trigram counts from the first 5M tokens (memory)
import collections
c3 = collections.Counter(zip(key.tolist(), t3[2:].tolist())); c2 = collections.Counter(key.tolist())
def ce_val():
    p_, c_, n_ = va[:-2], va[1:-1], va[2:]
    l_uni = -np.log(uni[n_]); l_big = -np.log(pb[c_, n_])
    k_ = (p_ * V + c_).tolist(); nl = n_.tolist(); l_tri = np.empty(len(nl))
    for j, (k, n) in enumerate(zip(k_, nl)):
        tot = c2.get(k, 0); l_tri[j] = -np.log((c3.get((k, n), 0) + lam * pb[c_[j], n]) / (tot + lam))
    return c_, l_uni, l_big, l_tri
c_, l_uni, l_big, l_tri = ce_val()
nv = np.bincount(c_, minlength=V).astype(float); m = lambda x: np.bincount(c_, weights=x, minlength=V) / np.maximum(nv, 1)
Hn = -(pb * np.log(pb)).sum(1)  # entropy of next given current (smoothed)
prev_ce = np.zeros(V)  # how predictable the word itself is from the previous word: CE of current token under bigram, per current word
l_cur = -np.log(pb[va[:-1], va[1:]]); prev_ce = np.bincount(va[1:], weights=l_cur, minlength=V) / np.maximum(np.bincount(va[1:], minlength=V), 1)
space = np.array([tk.decode([i]).startswith(' ') for i in range(V)])
np.savez(OUT, cnt=cnt, nv=nv, uni_ce=m(l_uni), big_ce=m(l_big), tri_ce=m(l_tri), Hn=Hn, prev_ce=prev_ce, space=space)
print('val CE uni %.3f big %.3f tri %.3f' % (l_uni.mean(), l_big.mean(), l_tri.mean()))
