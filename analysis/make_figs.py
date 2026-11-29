# Paper figures as vector PDF in figs/. Numbers come from notebook/results.jsonl (tags why, scale13, rs12) and runs/*.npy; notebook/RESULTS.md rounds 10-13 hold the same tables.
import json, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..'); os.makedirs('figs', exist_ok=True)
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.edgecolor': '#555', 'xtick.color': '#333', 'ytick.color': '#333',
                     'axes.grid': True, 'grid.color': '#e6e6e3', 'grid.linewidth': 0.5, 'legend.frameon': False, 'pdf.fonttype': 42})
GREY, BLUE, ORANGE, AQUA = '#76766f', '#2a78d6', '#eb6834', '#1baf7a'
COL = 3.35

# ---- Figure 1: gain in 9 settings + loss vs steps ----
S = ['2 layers, width 64, 450 steps', '4 layers, width 32, 450 steps', '2 layers, width 32, 800 steps', '2 layers, width 128, 250 steps',
     '8 layers, width 32, 250 steps', '8 layers, loud start, 150 steps', '4 layers, w64, loud start, 150 st.', 'context 256, 450 steps', 'vocabulary 4096, 450 steps']
gate = [0.038, 0.025, 0.027, 0.024, 0.010, 0.066, 0.014, 0.004, 0.019]
offs = [0.0344, 0.0329, 0.0392, 0.0307, 0.0678, 0.0881, 0.0094, 0.0107, 0.0538]  # train-only table runs/trW_k05.npy, tag pf13b
depth = [2, 4, 6, 8]; d_gate = [-0.002, 0.018, 0.005, 0.010]; d_off = [-0.001, 0.040, 0.025, 0.068]  # w32, 250 steps, tags why / pf13c
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.6), gridspec_kw={'width_ratios': [1.35, 1]})
y = np.arange(len(S))[::-1]; h = 0.36
ax[0].barh(y + h / 2, gate, h, color=BLUE, label='standard output gate')
ax[0].barh(y - h / 2, offs, h, color=ORANGE, label=r'standard gate + per-word offset $\exp(-W/2)$')
ax[0].set_yticks(y); ax[0].set_yticklabels(S); ax[0].grid(axis='y', visible=False); ax[0].axvline(0, color='#555', lw=0.6)
ax[0].set_xlabel('loss drop vs. no gate (nats)'); ax[0].legend(loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=7, handlelength=1.2)
ax[0].set_title('(a) gain in 9 small-scale settings', fontsize=8, loc='left')
ax[1].axhline(0, color='#555', lw=0.6)
for c, v, lab in [(BLUE, d_gate, 'standard gate'), (ORANGE, d_off, 'gate + offset')]:
    ax[1].plot(depth, v, '-o', color=c, ms=3.2, lw=1.4, label=lab)
ax[1].set_xticks(depth); ax[1].set_xlabel('layers (width 32, 250 steps)'); ax[1].set_ylabel('loss drop vs. no gate (nats)'); ax[1].legend(fontsize=7, loc='upper left')
ax[1].set_title('(b) gain grows with depth', fontsize=8, loc='left')
fig.tight_layout(w_pad=1.2); fig.savefig('figs/fig1_main.pdf'); plt.close(fig)

# ---- Figure 2: learned per-word volume falls with W ----
st = np.load('runs/word_stats.npz'); W = st['uni_ce'] - st['big_ce']; cnt = st['cnt']; m = cnt >= 200
fig, ax = plt.subplots(figsize=(COL, 2.1))
q = np.quantile(W[m], np.linspace(0, 1, 11)); bb = np.clip(np.digitize(W[m], q[1:-1]), 0, 9); mid = [np.median(W[m][bb == k]) for k in range(10)]
for f, c, lab in [('wv_L2d64', ORANGE, '2 layers, width 64'), ('wv_L4d32', BLUE, '4 layers, width 32'), ('wv_L8d32', AQUA, '8 layers, width 32')]:
    v = np.load(f'runs/{f}.npy').mean(0)[m]; b = np.clip(np.digitize(W[m], q[1:-1]), 0, 9)
    ax.plot(mid, [v[b == k].mean() for k in range(10)], '-o', color=c, ms=3, lw=1.3, label=f'learned table, {lab}')
ax.set_xlabel(r'$W(w)$ of the current word (nats)'); ax.set_ylabel('attention volume'); ax.set_ylim(0, 1); ax.legend(fontsize=6.5)
fig.tight_layout(); fig.savefig('figs/fig2_law.pdf'); plt.close(fig)

# ---- Figure 3: logit lens, where the prediction forms ----
va = np.memmap('data/val.bin', dtype=np.uint16, mode='r'); r = np.random.default_rng(123); i = r.integers(0, len(va) - 64 - 1, 256)
x = np.stack([va[j:j + 64].astype(np.int64) for j in i])[:64].reshape(-1); Wx = W[x]; t = np.digitize(Wx, np.quantile(Wx, [1 / 3, 2 / 3]))
B = np.load('runs/vis_why_base_lce.npy'); A = np.load('runs/vis_why_law2_lce.npy'); G = np.load('runs/vis_why_std_lce.npy')
fig, ax = plt.subplots(figsize=(COL, 2.6)); Ls = np.arange(B.shape[0])
ax.axhline(0, color='#555', lw=0.6)
ax.plot(Ls, [(B[l] - A[l])[t == 2].mean() for l in Ls], '-o', color=ORANGE, ms=3, lw=1.4, label='per-word volume, words with high $W$')
ax.plot(Ls, [(B[l] - A[l])[t == 0].mean() for l in Ls], '-s', color=BLUE, ms=3, lw=1.4, label='per-word volume, words with low $W$')
ax.plot(Ls, [(B[l] - G[l])[t == 2].mean() for l in Ls], ':^', color=GREY, ms=3, lw=1.1, label='standard gate, words with high $W$')
ax.set_xlabel('read-out point (0 = word table, 8 = last layer)'); ax.set_ylabel('loss drop vs. no gate'); ax.set_xticks(Ls); ax.legend(fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1)
fig.tight_layout(); fig.savefig('figs/fig3_lens.pdf'); plt.close(fig)

# ---- Figure 4: random formula search, bigram vs trigram ----
cf = {c['id']: c for c in json.load(open('runs/rs/cfgs.json'))}; base_ = {4: 4.753, 6: 4.7256}; pts = {}
for l in open('notebook/results.jsonl'):
    rr = json.loads(l)
    if rr.get('tag') == 'rs12':
        cid = int(rr['wvbias'].split('/c')[1].split('_')[0]); pts.setdefault((cf[cid]['stat'], rr['L']), []).append(base_[rr['L']] - rr['val'])
names = [('W', 'bigram'), ('Wrel', 'bigram\n/ unigram'), ('Wn', 'entropy\nform'), ('W3', 'trigram')]
fig, ax = plt.subplots(figsize=(COL, 2.1))
for k, (s, nm) in enumerate(names):
    for L_, c, mk in [(4, ORANGE, 'o'), (6, BLUE, 's')]:
        g = pts.get((s, L_), [])
        ax.scatter(k + (np.arange(len(g)) - (len(g) - 1) / 2) * 0.07 + (0.12 if L_ == 6 else -0.12), g, s=12, color=c, marker=mk, label=f'{L_} layers' if k == 0 else None, zorder=3)
ax.set_xticks(range(4)); ax.set_xticklabels([n for _, n in names], fontsize=6.5); ax.grid(axis='x', visible=False)
ax.set_ylabel('loss drop vs. no gate (nats)'); ax.set_ylim(0, 0.065); ax.legend(fontsize=6.5, loc='upper right')
fig.tight_layout(); fig.savefig('figs/fig4_search.pdf'); plt.close(fig)
print('ok', sorted(os.listdir('figs')), {k: np.round(v, 3).tolist() for k, v in pts.items()})
