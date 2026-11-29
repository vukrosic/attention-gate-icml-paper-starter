# Small decoder-only transformer test bed for the attention output gate (RMSNorm, RoPE, QK-norm, SwiGLU, tied word tables). Muon on block matrices, Adam on tables. One run appends one JSON line to --out.
import argparse, json, math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
p = argparse.ArgumentParser()
p.add_argument('--gate', type=int, default=0); p.add_argument('--lr', type=float, default=0.02)
p.add_argument('--d', type=int, default=64); p.add_argument('--L', type=int, default=4); p.add_argument('--H', type=int, default=4)
p.add_argument('--T', type=int, default=64); p.add_argument('--B', type=int, default=16); p.add_argument('--steps', type=int, default=200)
p.add_argument('--gates', default=''); p.add_argument('--gbias', type=float, default=0.0); p.add_argument('--cscale', default=''); p.add_argument('--gsrc', default='x'); p.add_argument('--threads', type=int, default=2); p.add_argument("--hextra", type=int, default=0); p.add_argument('--qknorm', type=int, default=1); p.add_argument('--seed', type=int, default=0); p.add_argument('--out', default='results.jsonl')
p.add_argument('--elr', type=float, default=3e-3); p.add_argument('--ve', default=''); p.add_argument('--vres', type=int, default=0)
p.add_argument('--gfreeze', type=int, default=0); p.add_argument('--goff', type=int, default=0); p.add_argument('--gdetach', type=int, default=0); p.add_argument('--tag', default=''); p.add_argument('--opt', default='muon'); p.add_argument('--alr', type=float, default=3e-3); p.add_argument('--glr', type=float, default=3e-3); p.add_argument('--oinit', type=float, default=1.0); p.add_argument('--olr', type=float, default=1.0); p.add_argument('--minit', type=float, default=1.0); p.add_argument('--escale', type=float, default=1.0); p.add_argument('--oerase', type=int, default=0); p.add_argument('--estd', type=float, default=0.02); p.add_argument('--ostart', default='rand'); p.add_argument('--selfk', type=int, default=0); p.add_argument('--init', default='torch'); p.add_argument('--gshape', default='elem'); p.add_argument('--wvwhere', default='at'); p.add_argument('--dumpwv', default=''); p.add_argument('--wvfix', default=''); p.add_argument('--dumpg', default=''); p.add_argument('--dumpce', default=''); p.add_argument('--wvtrain', type=int, default=0); p.add_argument('--wvbias', default=''); p.add_argument('--vcurve', type=int, default=0); p.add_argument('--dumpvis', default=''); p.add_argument('--wvtest', default='')
p.add_argument('--V', type=int, default=1024); p.add_argument('--data', default='')
a = p.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
D = __import__('os').path.dirname(__import__('os').path.abspath(__file__)) + '/data/'
if a.data: D = a.data.rstrip('/') + '/'
tr = np.memmap(D + 'train.bin', dtype=np.uint16, mode='r'); va = np.memmap(D + 'val.bin', dtype=np.uint16, mode='r')
rng = np.random.default_rng(a.seed)
def batch(src, n, r):
    i = r.integers(0, len(src) - a.T - 1, n)
    x = torch.from_numpy(np.stack([src[j:j + a.T + 1].astype(np.int64) for j in i])); return x[:, :-1], x[:, 1:]
vx, vy = batch(va, 256, np.random.default_rng(123))  # fixed val set, same for every run

CTX = {}; REC = [False]; RTRACE = []; GD = None  # attention write / word size during the first 60 steps
_pp = torch.arange(a.T)[:, None] * (1 / 10000 ** (torch.arange(0, a.d, 2) / a.d)); POS = torch.cat([_pp.sin(), _pp.cos()], -1) * math.sqrt(1.0)
class Attn(nn.Module):
    def __init__(s):
        super().__init__(); d = a.d; s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.g = None; s.qn = nn.RMSNorm(d // a.H); s.kn = nn.RMSNorm(d // a.H)
        hd = d // a.H; f = 1 / 10000 ** (torch.arange(0, hd, 2) / hd); t = torch.arange(a.T)[:, None] * f
        s.register_buffer('cos', t.cos()); s.register_buffer('sin', t.sin())
    def rope(s, x):
        x1, x2 = x[..., ::2], x[..., 1::2]; return torch.stack([x1 * s.cos - x2 * s.sin, x1 * s.sin + x2 * s.cos], -1).flatten(-2)
    def forward(s, x, stats):
        B, T, d = x.shape; q, k, v = s.qkv(x).view(B, T, 3, a.H, d // a.H).permute(2, 0, 3, 1, 4)
        if getattr(s, 've', None) is not None: v = v + s.vl * s.ve(CTX['tok']).view(B, T, a.H, d // a.H).transpose(1, 2)  # value embeddings
        if a.vres:
            if 'v1' not in CTX: CTX['v1'] = v
            else: v = s.vl * v + (1 - s.vl) * CTX['v1']  # value residual
        if a.qknorm: q, k = s.qn(q), s.kn(k)
        q, k = s.rope(q), s.rope(k)
        lg = q @ k.transpose(-1, -2) / math.sqrt(d // a.H); lg = lg.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), -1e9)
        pr = lg.softmax(-1)
        if CTX.get('alpha', 0) > 0: pr = (1 - CTX['alpha']) * pr + CTX['alpha'] * torch.eye(T)  # early steps: attention partly forced onto the token itself
        y = (pr @ v).transpose(1, 2).reshape(B, T, d)
        if stats is not None:
            stats['maxlogit'] = max(stats.get('maxlogit', 0), lg.max().item())
            stats.setdefault('sink', []).append(pr[..., 8:, 0].mean().item())  # attention on position 0, queries 8+
        if s.g is not None and not (a.goff and stats is not None):
            gin = {'x': x, 'emb': CTX['emb'].detach() if a.gdetach else CTX['emb'], 'tab': CTX.get('tab'), 'const': torch.ones_like(x), 'pos': POS[:T].expand(B, T, d), 'attn': y, 'vec': None, 'scalar': None, 'wvol': None}[a.gsrc]
            gv = torch.sigmoid((s.gv if a.gsrc in ('vec', 'scalar') else s.wv(CTX['tok']) if a.gsrc == 'wvol' else s.g(gin)) + a.gbias + (s.wb[CTX['tok']][..., None] if getattr(s, 'wb', None) is not None else 0))
            if a.gshape == 'head' and a.gsrc not in ('vec', 'scalar'): gv = gv.repeat_interleave(d // a.H, -1)  # one value per head, spread over its channels
            y = y * gv
            if GD is not None: GD.append(gv.detach().float().expand_as(y).mean(-1))  # mean gate per position (B, T)
            if stats is not None: stats.setdefault('gstd', []).append(round(gv.float().expand_as(y).reshape(-1, d).mean(0).std().item(), 3))
            if stats is not None: stats.setdefault('gmean', []).append(round(gv.mean().item(), 3))  # elementwise, query-dependent, after attention, before o_proj
        if getattr(s, 'c', None) is not None: y = y * s.c  # fixed constant, no learned gate
        out = s.o(y)
        if CTX.get('rec'): CTX.setdefault('aw', []).append(out.detach().float().pow(2).mean().sqrt().item())
        return out
class Block(nn.Module):
    def __init__(s):
        super().__init__(); d = a.d; s.n1 = nn.RMSNorm(d); s.n2 = nn.RMSNorm(d); s.at = Attn()
        h = int(8 * d / 3) + a.hextra; s.w1 = nn.Linear(d, h, bias=False); s.w3 = nn.Linear(d, h, bias=False); s.w2 = nn.Linear(h, d, bias=False)
    def forward(s, x, st):
        x = x + s.at(s.n1(x), st); h = s.n2(x); u = s.w2(F.silu(s.w1(h)) * s.w3(h))
        if getattr(s, 'mv', None) is not None: u = u * torch.sigmoid(s.mv(CTX['tok']))
        return x + u
class LM(nn.Module):
    def __init__(s):
        super().__init__(); s.e = nn.Embedding(a.V, a.d); s.bs = nn.ModuleList([Block() for _ in range(a.L)]); s.n = nn.RMSNorm(a.d)
        nn.init.normal_(s.e.weight, std=a.estd)  # word table start size (GPT-2 uses 0.02)
    def forward(s, x, st=None):
        al = CTX.get('alpha', 0); CTX.clear(); CTX['alpha'] = al; CTX['tok'] = x; h = s.e(x) * a.escale; CTX['emb'] = F.rms_norm(h, (a.d,)); CTX['rec'] = REC[0]; CTX['ew'] = h.detach().float().pow(2).mean().sqrt().item()
        if getattr(s, 'gt', None) is not None: CTX['tab'] = F.rms_norm(s.gt(x), (a.d,))  # the word itself, before any mixing
        for b in s.bs: h = b(h, st)
        return F.linear(s.n(h), s.e.weight)
m = LM()
with torch.no_grad():
    if a.init == 'gpt2':  # GPT-2 / Megatron recipe: every matrix N(0, 0.02), residual writers 0.02/sqrt(2L)
        for b in m.bs:
            for w in (b.at.qkv.weight, b.w1.weight, b.w3.weight): nn.init.normal_(w, std=0.02)
            for w in (b.at.o.weight, b.w2.weight): nn.init.normal_(w, std=0.02 / math.sqrt(2 * a.L))
    for b in m.bs:
        w = b.at.o.weight; fn = w.norm()
        if a.ostart == 'eye': w.copy_(torch.eye(a.d) * fn / math.sqrt(a.d))  # same size, no randomness
        if a.ostart == 'orth': q_, _ = torch.linalg.qr(torch.randn(a.d, a.d)); w.copy_(q_ * fn / math.sqrt(a.d))  # random rotation, flat spectrum, same size
    for b in m.bs: b.at.o.weight.mul_(a.oinit); b.w2.weight.mul_(a.minit)  # attention / MLP output matrices start at oinit / minit x usual size
W0 = [b.at.o.weight.detach().clone() for b in m.bs]  # start of each attention output matrix
# gates are added after the model is built, from their own random stream, so every arm has identical other weights
mask = a.gates or ('1' * a.L if a.gate else '0' * a.L); assert len(mask) == a.L
if a.cscale:
    for b, c in zip(m.bs, a.cscale.split(',')): b.at.c = float(c) if float(c) != 1 else None
gg = torch.Generator().manual_seed(1000 + a.seed)
for b, c in zip(m.bs, mask):
    if c == '1':
        no = {'elem': a.d, 'head': a.H, 'tok': 1}[a.gshape]  # gate outputs per token: one per channel, one per head, or one in all
        b.at.g = nn.Linear(a.d, no, bias=False)
        with torch.no_grad(): b.at.g.weight.copy_((torch.rand(no, a.d, generator=gg) * 2 - 1) / math.sqrt(a.d))
        if a.gfreeze: b.at.g.weight.requires_grad_(False)
        if a.gsrc == 'wvol':  # one learned attention volume per word per layer: a lookup table, no matrix
            wv = nn.Embedding(a.V, 1); nn.init.zeros_(wv.weight)
            if a.gfreeze: nn.init.normal_(wv.weight, std=1.0, generator=gg); wv.weight.requires_grad_(False)  # control: random fixed volume per word
            if a.wvfix:  # control: volume per word fixed from a file, not learned
                v_ = np.load(a.wvfix); v_ = v_[list(m.bs).index(b)] if v_.ndim == 2 else v_; v_ = torch.from_numpy(v_).float().clamp(1e-3, 1 - 1e-3); wv.weight.requires_grad_(bool(a.wvtrain)); wv.weight.data.copy_((v_ / (1 - v_)).log()[:, None])  # --wvtrain 1: start from the file, keep learning
            if a.wvwhere == 'mlp': b.mv = wv; b.at.g = None; continue  # control: same table scales the MLP output instead
            b.at.wv = wv; b.at.g = nn.Identity()
        if a.gsrc in ('vec', 'scalar'):
            with torch.no_grad(): w0 = b.at.g.weight.sum(1).clone()  # same start as the constant gate
            b.at.gv = nn.Parameter(w0 if a.gsrc == 'vec' else w0.mean().reshape(1)); b.at.gv.requires_grad_(not a.gfreeze)
            b.at.g = nn.Identity()
if a.wvbias:  # fixed per-word logit offset (from the law) added to the gate's input, gate itself unchanged
    v_ = np.load(a.wvbias); v_ = torch.from_numpy(v_).float().clamp(1e-3, 1 - 1e-3); lv_ = (v_ / (1 - v_)).log()
    for j_, (b, c) in enumerate(zip(m.bs, mask)):
        if c == '1': b.at.register_buffer('wb', lv_[j_] if lv_.ndim == 2 else lv_)
if a.ve:
    for b, c in zip(m.bs, a.ve):
        if c == '1':
            b.at.ve = nn.Embedding(a.V, a.d); nn.init.normal_(b.at.ve.weight, std=0.02, generator=gg); b.at.vl = nn.Parameter(torch.tensor(0.5))
if a.vres:
    for b in m.bs[1:]: b.at.vl = nn.Parameter(torch.tensor(0.5))
if a.gsrc == 'tab':
    m.gt = nn.Embedding(a.V, a.d); nn.init.normal_(m.gt.weight, std=0.02, generator=gg)

def ns(G):  # Newton-Schulz quintic, as in Muon
    X = G / (G.norm() + 1e-7); t = X.shape[0] > X.shape[1]; X = X.T if t else X
    for _ in range(5): A = X @ X.T; X = 3.4445 * X + (-4.7750 * A + 2.0315 * A @ A) @ X
    return X.T if t else X
emb_names = ('e.weight', 've.weight', 'gt.weight', 'wv.weight', 'mv.weight')
mats = [q for n_, q in m.named_parameters() if q.ndim == 2 and not n_.endswith(emb_names) and q.requires_grad]
embs = [q for n_, q in m.named_parameters() if n_.endswith(emb_names)]
rest = [q for n_, q in m.named_parameters() if q.ndim < 2]
mom = [torch.zeros_like(q) for q in mats]
OIDS = {id(b.at.o.weight) for b in m.bs}  # attention output matrices get --olr x the Muon rate
gvs = [q for n_, q in m.named_parameters() if n_.endswith(('.gv', 'wv.weight', 'mv.weight')) and q.requires_grad]; embs = [q for q in embs if all(q is not g for g in gvs)]; rest = [q for q in rest if all(q is not g for g in gvs)]
groups = [dict(params=embs, lr=a.elr, base=a.elr), dict(params=gvs, lr=a.glr, base=a.glr), dict(params=rest, lr=a.alr if a.opt == 'adam' else 3e-3, base=a.alr if a.opt == 'adam' else 3e-3)]
if a.opt == 'adam': groups.append(dict(params=mats, lr=a.alr, base=a.alr)); mats = []; mom = []
adam = torch.optim.Adam(groups, betas=(0.9, 0.95))  # embedding tables at --elr, norms/scalars at 3e-3
def sched(i):  # warmup 10%, stable, decay last 20%
    w, dcy = int(0.1 * a.steps), int(0.8 * a.steps)
    return (i + 1) / w if i < w else (1.0 if i < dcy else (a.steps - i) / (a.steps - dcy))
def val(st=None):
    with torch.no_grad(): return F.cross_entropy(m(vx, st).view(-1, a.V), vy.reshape(-1)).item()
def word_vis(nseq=16):  # per layer input: share of positions where the residual's nearest word (tied table) is the current word
    xs = vx[:nseq]; acc = []
    with torch.no_grad():
        CTX['tok'] = xs; h = m.e(xs) * a.escale; CTX['emb'] = F.rms_norm(h, (a.d,))
        for b in m.bs:
            acc.append(round(((F.rms_norm(h, (a.d,)) @ m.e.weight.T).argmax(-1) == xs).float().mean().item(), 3)); h = b(h, None)
        acc.append(round(((F.rms_norm(h, (a.d,)) @ m.e.weight.T).argmax(-1) == xs).float().mean().item(), 3))
    return acc
VIS = {}
def write_ratio():  # rms of what attention and MLP write into the residual, divided by rms of the embedding, averaged over layers
    out = {}
    def hk(name):
        def f(mod, inp, o): out.setdefault(name, []).append(o.float().pow(2).mean().sqrt().item())
        return f
    hs = [b.at.register_forward_hook(hk('at')) for b in m.bs] + [b.w2.register_forward_hook(hk('mlp')) for b in m.bs]
    with torch.no_grad(): m(vx[:32]); e = (m.e(vx[:32]) * a.escale).pow(2).mean().sqrt().item()
    for h_ in hs: h_.remove()
    return round(float(np.mean(out['at'])) / e, 3), round(float(np.mean(out['mlp'])) / e, 3)
wr0 = write_ratio(); RFULL = {}; VC = {}
t0 = time.time(); diverged = False; losses = []
for i in range(a.steps):
    CTX['alpha'] = max(0.0, 1 - i / a.selfk) if a.selfk else 0.0
    x, y = batch(tr, a.B, rng); REC[0] = i < int(0.4 * a.steps); loss = F.cross_entropy(m(x).view(-1, a.V), y.reshape(-1)); REC[0] = False
    if i % 10 == 0 or i == a.steps - 1: VIS[i] = word_vis()
    if i < int(0.4 * a.steps): RTRACE.append(round(float(np.mean(CTX['aw'])) / CTX['ew'], 3))
    if i % 25 == 0: RFULL[i] = write_ratio()
    if a.vcurve and i % a.vcurve == 0:
        with torch.no_grad(): VC[i] = round(F.cross_entropy(m(vx[:64]).view(-1, a.V), vy[:64].reshape(-1)).item(), 4)
    if not torch.isfinite(loss) or loss.item() > 12: diverged = True; break
    losses.append(loss.item()); adam.zero_grad(); [q.grad.zero_() for q in mats if q.grad is not None]; loss.backward()
    f = sched(i)
    with torch.no_grad():
        for q, mb in zip(mats, mom):
            mb.mul_(0.95).add_(q.grad); u = ns(q.grad + 0.95 * mb)  # nesterov
            q.add_(u, alpha=-a.lr * f * max(1, q.shape[0] / q.shape[1]) ** 0.5 * (a.olr if id(q) in OIDS else 1.0))
    if a.oerase and i < a.oerase:
        with torch.no_grad():
            for b, w0 in zip(m.bs, W0): b.at.o.weight.sub_(w0 / a.oerase)  # remove the start linearly over the first oerase steps, learned part kept
    for g in adam.param_groups: g['lr'] = g['base'] * f
    adam.step()
CTX['alpha'] = 0.0; st = {}; vl = float('nan') if diverged else val(st)
wr1 = write_ratio() if not diverged else None
VSW = {}
if a.wvtest:  # after training, swap each layer's volume table for another file's and re-measure val (is the gain the test-time gating or the trained weights?)
    for f_ in a.wvtest.split(','):
        keep = [b.at.wv.weight.data.clone() for b in m.bs if getattr(b.at, 'wv', None) is not None]
        for j_, b in enumerate([b for b in m.bs if getattr(b.at, 'wv', None) is not None]):
            v_ = np.load(f_); v_ = v_[j_] if v_.ndim == 2 else v_; v_ = torch.from_numpy(v_).float().clamp(1e-3, 1 - 1e-3); b.at.wv.weight.data.copy_((v_ / (1 - v_)).log()[:, None])
        VSW[f_] = round(val(), 4)
        for b, k_ in zip([b for b in m.bs if getattr(b.at, 'wv', None) is not None], keep): b.at.wv.weight.data.copy_(k_)
with torch.no_grad():  # how much of the start is still in the final attention output matrix
    o_keep = [round((b.at.o.weight * w0).sum().item() / (w0.norm().item() ** 2 + 1e-12), 3) for b, w0 in zip(m.bs, W0)]  # coefficient of W0 in W_final
    o_ratio = [round(w0.norm().item() / ((b.at.o.weight - w0).norm().item() + 1e-12), 3) for b, w0 in zip(m.bs, W0)]  # start size / learned change size
r = dict(V=a.V, vswap=VSW, wvfix=a.wvfix, wvtrain=a.wvtrain, wvbias=a.wvbias, vcurve=VC, wvwhere=a.wvwhere, gshape=a.gshape, init=a.init, rfull=RFULL, vis=VIS, rtrace=RTRACE, r30=round(float(np.mean(RTRACE[:30])), 3) if RTRACE else None, selfk=a.selfk, ostart=a.ostart, estd=a.estd, minit=a.minit, escale=a.escale, oerase=a.oerase, wr0=wr0, wr1=wr1, o_keep=o_keep, o_ratio=o_ratio, opt=a.opt, alr=a.alr, tag=a.tag, elr=a.elr, ve=a.ve, vres=a.vres, gfreeze=a.gfreeze, goff=a.goff, gdetach=a.gdetach, gsrc=a.gsrc, cscale=a.cscale, gates=mask, gbias=a.gbias, oinit=a.oinit, olr=a.olr, gmean=st.get('gmean'), gstd=st.get('gstd'), glr=a.glr, gate=a.gate, hextra=a.hextra, params=sum(q.numel() for q in m.parameters()), lr=a.lr, d=a.d, L=a.L, T=a.T, steps=a.steps, qknorm=a.qknorm, seed=a.seed, diverged=diverged,
         val=vl, train_last=float(np.mean(losses[-10:])) if losses else None, maxlogit=st.get('maxlogit'),
         sink=float(np.mean(st['sink'])) if 'sink' in st else None, secs=round(time.time() - t0, 1))
if a.dumpg:  # mean gate value per current word and layer on the val set, for gate-driven arms
    GD = []
    with torch.no_grad(): m(vx)
    gl = torch.stack(GD).numpy(); tk_ = vx.numpy().reshape(-1); out_ = np.full((len(GD), a.V), np.nan)
    for l_ in range(len(GD)):
        s_ = np.bincount(tk_, weights=gl[l_].reshape(-1), minlength=a.V); n_ = np.bincount(tk_, minlength=a.V); out_[l_] = np.where(n_ > 0, s_ / np.maximum(n_, 1), np.nan)
    np.save(a.dumpg, out_); np.save(a.dumpg.replace('.npy', '_pos.npy'), gl); GD = None
if a.dumpce:  # mean val loss per current word (V,), for the context-gain law
    with torch.no_grad(): ce_ = F.cross_entropy(m(vx).view(-1, a.V), vy.reshape(-1), reduction='none').numpy()
    tk_ = vx.numpy().reshape(-1); n_ = np.bincount(tk_, minlength=a.V); np.save(a.dumpce, np.where(n_ > 0, np.bincount(tk_, weights=ce_, minlength=a.V) / np.maximum(n_, 1), np.nan)); np.save(a.dumpce.replace('.npy', '_n.npy'), n_)
if a.dumpvis:  # per position and layer input: is the residual's nearest word the current word? (L+1, N) on val[:64]
    xs = vx[:64]; acc = []
    with torch.no_grad():
        CTX['tok'] = xs; h = m.e(xs) * a.escale; CTX['emb'] = F.rms_norm(h, (a.d,))
        ys = vy[:64]; nxt = []; lce = []
        for l_ in range(a.L + 1):
            z_ = F.rms_norm(h, (a.d,)) @ m.e.weight.T; acc.append((z_.argmax(-1) == xs).reshape(-1).numpy()); nxt.append((z_.argmax(-1) == ys).reshape(-1).numpy())
            lce.append(F.cross_entropy(z_.view(-1, a.V), ys.reshape(-1), reduction='none').numpy())  # logit-lens loss of the next token at this layer input
            if l_ < a.L: h = m.bs[l_](h, None)
    np.save(a.dumpvis, np.stack(acc)); np.save(a.dumpvis.replace('.npy', '_next.npy'), np.stack(nxt)); np.save(a.dumpvis.replace('.npy', '_lce.npy'), np.stack(lce).astype(np.float32))
if a.dumpwv: np.save(a.dumpwv, np.stack([torch.sigmoid(b.at.wv.weight[:, 0]).detach().numpy() for b in m.bs if getattr(b.at, 'wv', None) is not None]))  # learned volume per word per layer
print(json.dumps(r)); open(a.out, 'a').write(json.dumps(r) + '\n')
