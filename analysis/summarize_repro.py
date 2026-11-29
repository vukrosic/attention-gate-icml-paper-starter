# Prints the reproduce.sh table: loss drop vs. no gate for the standard gate and for gate + offset, next to the paper's numbers.
import json, sys
PAPER = {'2 layers, width 64, 450 steps': (0.038, 0.034), '4 layers, width 32, 450 steps': (0.025, 0.033),
         '2 layers, width 32, 800 steps': (0.027, 0.039), '2 layers, width 128, 250 steps': (0.024, 0.031),
         '8 layers, width 32, 250 steps': (0.010, 0.068), '8 layers, loud start, 150 steps': (0.066, 0.088),
         '4 layers, width 64, loud start, 150 steps': (0.014, 0.009), 'context 256, 450 steps': (0.004, 0.011),
         'vocabulary 4096, 450 steps': (0.019, 0.054)}
val = {}
for l in open(sys.argv[1] if len(sys.argv) > 1 else 'results_repro.jsonl'):
    r = json.loads(l); s, arm = r['tag'].split('|'); val[(s, arm)] = r['val']
rows = []
print(f"{'setting':44s} {'no gate':>8s} {'gate':>7s} {'offset':>7s}   paper: {'gate':>6s} {'offset':>7s}")
for s, (pg, po) in PAPER.items():
    if (s, 'offset') not in val: continue
    b = val[(s, 'nogate')]; g = b - val[(s, 'gate')]; o = b - val[(s, 'offset')]; rows.append((g, o, pg, po))
    print(f"{s:44s} {b:8.4f} {g:+7.3f} {o:+7.3f}          {pg:+6.3f} {po:+7.3f}")
n = len(rows)
if n:
    m = [sum(x[i] for x in rows) / n for i in range(4)]
    print(f"{'mean over ' + str(n) + ' settings':44s} {'':8s} {m[0]:+7.3f} {m[1]:+7.3f}          {m[2]:+6.3f} {m[3]:+7.3f}")
