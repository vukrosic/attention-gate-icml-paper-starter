# Which words does the learned per-word attention volume turn down? Usage: python3 analysis/word_volume.py runs/wv_L2d64.npy
import sys, json, numpy as np
from tokenizers import Tokenizer
tk = Tokenizer.from_file('data/tokenizer.json')
wv = np.load(sys.argv[1]); tr = np.fromfile('data/train.bin', dtype=np.uint16); cnt = np.bincount(tr, minlength=1024)
seen = cnt > 50
w = lambda i: repr(tk.decode([int(i)]))
for l, v in enumerate(wv):
    o = np.argsort(v); o = o[seen[o]]
    print(f'layer {l}: mean {v[seen].mean():.3f}, std {v[seen].std():.3f}, rank corr with log count {np.corrcoef(np.argsort(np.argsort(v[seen])), np.argsort(np.argsort(cnt[seen])))[0,1]:+.2f}')
    print('  lowest :', ' '.join(f'{w(i)}={v[i]:.2f}' for i in o[:15]))
    print('  highest:', ' '.join(f'{w(i)}={v[i]:.2f}' for i in o[-15:]))

# prediction: a word whose next token is decided by the word itself (low bigram entropy) gets a low attention volume
nxt = np.zeros((1024, 1024)); np.add.at(nxt, (tr[:-1], tr[1:]), 1)
p = nxt / np.maximum(nxt.sum(1, keepdims=True), 1); H = -(p * np.log(np.where(p > 0, p, 1))).sum(1)  # entropy of next token given this token
space = np.array([tk.decode([i]).startswith(' ') for i in range(1024)])
rk = lambda x: np.argsort(np.argsort(x))
for l, v in enumerate(wv):
    s = seen
    print(f'layer {l}: rank corr(volume, next-token entropy) {np.corrcoef(rk(v[s]), rk(H[s]))[0,1]:+.2f}; mean volume word-start {v[s & space].mean():.3f} vs inside-word {v[s & ~space].mean():.3f}; '
          f'within word-starts corr {np.corrcoef(rk(v[s & space]), rk(H[s & space]))[0,1]:+.2f}, within inside-word {np.corrcoef(rk(v[s & ~space]), rk(H[s & ~space]))[0,1]:+.2f}')
