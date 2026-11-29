# Random search over per-word gate-offset formulas: v = exp(-k * stat) * s^[word start], applied to a subset of layers (others get logit 0).
import numpy as np, json
S = np.load('runs/word_stats.npz'); n = S['nv']; ok = n > 0; sp = S['space'].astype(float)
stats = {'W': S['uni_ce'] - S['big_ce'], 'W3': S['uni_ce'] - S['tri_ce'], 'Wn': np.clip(S['uni_ce'] - S['Hn'], 0, None), 'Wrel': (S['uni_ce'] - S['big_ce']) / S['uni_ce'] * 4}
r = np.random.default_rng(12); cfgs = []
for i in range(24):
    c = dict(id=i, stat=str(r.choice(list(stats))), k=float(r.choice([0.5, 0.75, 1.0, 1.5, 2.0])), s=float(r.choice([0.5, 0.75, 1.0, 1.0, 1.5])), layers=str(r.choice(['all', 'all', 'first_half', 'skip_last'])))
    v = np.exp(-c['k'] * np.nan_to_num(stats[c['stat']])) * c['s'] ** sp; v = np.clip(np.where(ok, v, np.average(v[ok], weights=n[ok])), 0.01, 0.99)
    for L in (4, 6):
        on = {'all': np.ones(L), 'first_half': np.arange(L) < L // 2, 'skip_last': np.arange(L) < L - 1}[c['layers']]
        np.save(f'runs/rs/c{i}_L{L}.npy', np.stack([v if o else np.full_like(v, 0.5) for o in on]).astype(np.float32))
    c['mean'] = round(float(np.average(v, weights=n + 1e-9)), 3); cfgs.append(c)
json.dump(cfgs, open('runs/rs/cfgs.json', 'w')); [print(c) for c in cfgs]
