# Which per-word statistic predicts the learned attention volume? Rank correlations, words seen >= 200 times.
import numpy as np, glob
S = np.load('runs/word_stats.npz'); cnt = S['cnt']; ok = (cnt >= 200) & (S['nv'] >= 20)
rk = lambda x: np.argsort(np.argsort(x)); rc = lambda x, y: np.corrcoef(rk(x), rk(y))[0, 1]
T = {f.split('wv_')[1][:-4]: np.load(f) for f in sorted(glob.glob('runs/wv_*.npy'))}
feats = dict(logcount=np.log(cnt), H_next=S['Hn'], big_ce=S['big_ce'], word_gain=S['uni_ce'] - S['big_ce'], ctx_gain=S['big_ce'] - S['tri_ce'],
             ctx_share=(S['big_ce'] - S['tri_ce']) / (S['uni_ce'] - S['tri_ce']), prev_ce=S['prev_ce'], space=S['space'].astype(float))
print('words used:', ok.sum())
print('%-12s' % 'table/layer' + ''.join('%10s' % k for k in feats))
for n, t in T.items():
    for l in range(t.shape[0]):
        print('%-12s' % f'{n}/{l}' + ''.join('%+10.2f' % rc(t[l][ok], f[ok]) for f in feats.values()))
# do tables from different models agree? mean over layers per model
M = {n: t.mean(0) for n, t in T.items()}; ks = list(M)
print('agreement between models (rank corr of layer-mean volume):')
for i in range(len(ks)):
    print('%-12s' % ks[i] + ''.join('%+7.2f' % rc(M[ks[i]][ok], M[k][ok]) for k in ks))
