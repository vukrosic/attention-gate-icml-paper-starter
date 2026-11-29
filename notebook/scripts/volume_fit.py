# Ceiling (GBT on all word stats) vs simple formulas for the layer-mean learned volume (logit). Held-out words, 5 folds.
import numpy as np, glob
from sklearn.ensemble import HistGradientBoostingRegressor as G
from sklearn.model_selection import KFold
S = np.load('runs/word_stats.npz'); cnt = S['cnt']; ok = (cnt >= 200) & (S['nv'] >= 20)
W = S['uni_ce'] - S['big_ce']; C = S['big_ce'] - S['tri_ce']
X = np.stack([np.log(cnt + 1), S['Hn'], S['big_ce'], W, C, S['prev_ce'], S['space']], 1)[ok]
lg = lambda v: np.log(v / (1 - v))
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
def cv(Xf, y, model):
    p = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Xf):
        p[te] = model().fit(Xf[tr], y[tr]).predict(Xf[te])
    return r2(y, p)
from sklearn.linear_model import LinearRegression as LR
print('%-10s %6s %6s %6s %6s %6s %6s' % ('model', 'GBT', 'W', 'W+sp', 'Hn', 'bigCE', 'lin-all'))
for f in sorted(glob.glob('runs/wv_*.npy')):
    t = np.load(f); y = lg(t.clip(1e-3, 1 - 1e-3)).mean(0)[ok]
    print('%-10s' % f.split('wv_')[1][:-4], ' '.join('%6.2f' % v for v in [
        cv(X, y, lambda: G(max_iter=200, learning_rate=0.05, max_leaf_nodes=15)),
        cv(X[:, [3]], y, LR), cv(X[:, [3, 6]], y, LR), cv(X[:, [1]], y, LR), cv(X[:, [2]], y, LR), cv(X, y, LR)]))
