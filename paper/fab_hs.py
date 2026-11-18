"""Edge-bias corners of designs A-F and of the hand-tuned cuts they start from (Fig. S2) -> fab_hs.json.

Each device is evaluated once at b = -2, 0 and +2 nm edge bias at its own resonance ("retuned" onto the D2 line), with no
re-pinning and the DFT beta measured on the biased feeder (runs v7_paper_hs<d>[_b<b>] for the designs, v7_hand_k<k>
and v7_paper_hand_k<k>_b<b> for the cuts, data/runs/; ring-down pole band +-0.5 %). Per corner: the resonance and Q
of the scored evaluation's ring-down, and, from its v5 dump (the objective's own cloud), the pair rate at every
visibility threshold and the visibility at every rate (hs.score).

    python fab_hs.py
"""
import json
import re

from hs import score
from registry import DES, HERE, HANDS, RUNS, tload

RD = re.compile(r'^\[ringdown/fdtdx\] it0: .* f_res=([0-9.]+) Q=([0-9.]+)')


def job(name, b):
    if name in DES:
        return f'v7_paper_hs{name}' + (f'_b{b}' if b else '')
    return f'v7_hand_{name}' if not b else f'v7_paper_hand_{name}_b{b}'


def corner(j):
    log, v5 = RUNS / j / 'campaign.log', RUNS / j / 'v5_it000.pt'
    rd = next((m for m in map(RD.match, log.read_text().splitlines()) if m), None)
    s = score(tload(v5))
    for k in ('R', 'Vbest'):
        s.pop(k)
    return dict(job=j, f_res_THz=float(rd.group(1)), Q_rd=float(rd.group(2)), **s)


out = {}
for name in tuple(DES) + HANDS:
    out[name] = {}
    for b in (-2, 0, 2):
        c = corner(job(name, b))
        if c is None:
            print(f'{name} b {b:+d}: {job(name, b)} not done')
            continue
        out[name][str(b)] = c
        f = c['fom']
        print(f"{name:4s} b {b:+d}: f {c['f_res_THz']:.3f} THz  Q {f['Q']:.0f} (rd {c['Q_rd']:.0f})  beta {f['beta']:.4f}  "
              f"g {f['g_GHz']:.3f}  R@.99/.97/.95 " + '/'.join(f"{c['R_at'][v]['R_k']:.2f}" for v in ('0.99', '0.97', '0.95'))
              + '  V@1e4/5e4/1e5 ' + '/'.join(f"{x['V']:.5f}" if x['V'] else '--' for x in c['V_at'].values()))
    c = out[name]
    if '0' in c:
        for b in ('-2', '2'):                                # the device's own mode, ~1.5 THz from the unbiased one
            if b in c:
                assert abs(c[b]['f_res_THz'] - c['0']['f_res_THz']) < 2.5, (name, b, c[b]['f_res_THz'])
(HERE / 'fab_hs.json').write_text(json.dumps(out, indent=1))
print('wrote', HERE / 'fab_hs.json')
