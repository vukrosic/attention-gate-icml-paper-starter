# Size of what the first attention layer writes, divided by the size of the word, at step 0, for common init recipes and real widths. No training.
import math, sys, torch, torch.nn.functional as F
torch.manual_seed(0); T = 1024; B = 2; V = 32000
def ratio(d, L, recipe, H=None):
    H = H or max(1, d // 128); hd = d // H
    e_std, w_std, o_std, e_mult = {'torch-default': (0.02, None, None, 1), 'gpt2': (0.02, 0.02, 0.02 / math.sqrt(2 * L), 1), 'std0.02': (0.02, 0.02, 0.02, 1),
                                  'gemma-like': (0.02, 0.02, 0.02 / math.sqrt(2 * L), math.sqrt(d)), 'emb-N(0,1)': (1.0, None, None, 1)}[recipe]
    def W(o, i, s): return (torch.rand(o, i) * 2 - 1) / math.sqrt(i) if s is None else torch.randn(o, i) * s
    tok = torch.randint(0, V, (B, T)); E = torch.randn(V, d) * e_std; x = E[tok] * e_mult
    Wq, Wk, Wv, Wo = W(d, d, w_std), W(d, d, w_std), W(d, d, w_std), W(d, d, o_std)
    h = F.rms_norm(x, (d,)); q, k, v = [(h @ w.T).view(B, T, H, hd).transpose(1, 2) for w in (Wq, Wk, Wv)]
    q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d) @ Wo.T
    return (y.pow(2).mean().sqrt() / x.pow(2).mean().sqrt()).item()
print('recipe        ' + ''.join(f'd={d:<6}' for d in (64, 256, 1024, 4096)))
for rec in ['torch-default', 'gpt2', 'std0.02', 'gemma-like', 'emb-N(0,1)']:
    print(f'{rec:14}' + ''.join(f'{ratio(d, 24, rec):<8.2f}' for d in (64, 256, 1024, 4096)))
