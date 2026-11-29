# Does the model's own context gain (bigram loss - model loss, per current word) predict the learned volume?
import numpy as np, glob, sys, warnings; warnings.filterwarnings('ignore')
S = np.load('runs/word_stats.npz'); ce = np.load(sys.argv[1] if len(sys.argv) > 1 else 'runs/ce_L2d64_base.npy'); n = np.load((sys.argv[1] if len(sys.argv) > 1 else 'runs/ce_L2d64_base.npy').replace('.npy', '_n.npy'))
ok = (S['cnt'] >= 200) & (n >= 15)
W = S['uni_ce'] - S['big_ce']; Cm = S['big_ce'] - ce; Tot = S['uni_ce'] - ce
rk = lambda x: np.argsort(np.argsort(x)); rc = lambda x, y: np.corrcoef(rk(x), rk(y))[0, 1]
lg = lambda v: np.log(v / (1 - v))
feats = dict(W=W, Cm=Cm, model_ce=ce, Cm_share=Cm / Tot, W_share=W / S['uni_ce'], space=S['space'].astype(float))
print('words', ok.sum(), ' mean Cm %.3f  mean W %.3f' % (Cm[ok].mean(), W[ok].mean()))
print('%-12s' % '' + ''.join('%10s' % k for k in feats))
for f in sorted(glob.glob('runs/wv_*.npy')):
    y = lg(np.load(f).clip(1e-3, 1 - 1e-3)).mean(0)
    print('%-12s' % f.split('wv_')[1][:-4] + ''.join('%+10.2f' % rc(y[ok], x[ok]) for x in feats.values()))
