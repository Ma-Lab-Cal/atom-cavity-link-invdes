"""The hand-tuned cuts against the designs they are the baselines of (Supplement 1, Section S4) -> pairs.json

Family: the uncut cavity with its first n = k - 4 front periods removed (cells 4..k-1), n = 1 to 11, each simulated
once (runs v7_hand_k<k>, data/runs/). For each cut: the figures of merit, the value at
each of the six targets (R at V_th = 0.99, 0.97, 0.95; Vbar at R0 = 1e4, 5e4, 1e5; nan where it cannot reach the
target) and the designs whose runs start from it (registry.py).

Gain decomposition (full model) from each design's baseline to the design, at the design's target: the cut's cloud with
the design's beta (step 'beta'), then also with the design's <C> reached through kappa at fixed g (C -> lam C,
kappa -> kappa / lam; step 'C'), and the design itself; the last ratio is what the design's cloud (the shape of the C
distribution over the trap: spread, g0, trap) adds.

    python pairs.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'rule'))
import registry  # noqa: E402
from rule import V_at_rate, at_threshold, cloud, exact_curves, moments, o  # noqa: E402

KS = range(5, 16)
TARGETS = (('V', 0.99), ('V', 0.97), ('V', 0.95), ('R', 1e4), ('R', 5e4), ('R', 1e5))


def target_value(ex, kind, x):
    return at_threshold(ex, x)[1] if kind == 'V' else V_at_rate(ex, x)


def score(d, kind, x, beta=None, lam=1.0):
    p = o.prepare(torch.as_tensor(d['C']).double() * lam, d['coords'], d['beta'] if beta is None else beta,
                  d['kappa'] / lam, d['pos'], d['w'])
    return target_value(exact_curves(p), kind, x)


out = dict(family={}, decomp={})
starts = {}
for n_, v in registry.DES.items():
    starts.setdefault(f'k{v[1]}', []).append(n_)
for k in KS:
    d = registry.dump(f'k{k}')
    a = d['aux']
    ex = exact_curves(cloud(d))
    vals = {f'{kind}{x:g}': target_value(ex, kind, x) for kind, x in TARGETS}
    reached = sum((v > 0) if kind == 'V' else np.isfinite(v) for (kind, _), v in zip(TARGETS, vals.values()))
    out['family'][k - 4] = dict(n=k - 4, k=k, kappa_GHz=a['kappa_tot_2pi_GHz'], Q=a['Q'], beta=a['beta'],
                                g_GHz=a['g_center_2pi_GHz'], C_center=a['C_center'], C_mean=a['C_mean'],
                                sigma_r=moments(cloud(d))['sigma_r'], V_max=a['V_max'], values=vals,
                                reached=int(reached), starts=starts.get(f'k{k}', []))
    m = out['family'][k - 4]
    print(f"n={k - 4} (keep {k}-69): kappa/2pi {m['kappa_GHz']:7.1f} GHz  Q {m['Q']:6.0f}  beta {m['beta']:.4f}  <C> "
          f"{m['C_mean']:6.2f}  V_max {m['V_max']:.4f} | " + '  '.join(
              f"{t} {(v / 1e3 if t[0] == 'V' else v):.4g}" for t, v in vals.items())
          + f" | reached {m['reached']}/6  starts {','.join(m['starts']) or '-'}")

for name in registry.DES:
    kind, x = registry.target(name)
    dd, dh = registry.dump(name), registry.dump(registry.partner(name))
    Cd, Ch = moments(cloud(dd))['C_mean'], moments(cloud(dh))['C_mean']
    v = [score(dh, kind, x), score(dh, kind, x, beta=dd['beta']), score(dh, kind, x, beta=dd['beta'], lam=Cd / Ch),
         score(dd, kind, x)]
    out['decomp'][name] = dict(partner=registry.partner(name), hand=v[0], beta=v[1], C=v[2], design=v[3], C_hand=Ch,
                               C_design=Cd, beta_hand=float(dh['beta']), beta_design=float(dd['beta']))
    if kind == 'V':
        print(f"{name} ({registry.partner(name)}): R {v[0] / 1e3:.2f}k -> beta {v[1] / 1e3:.2f}k (x{v[1] / v[0]:.3f}) -> "
              f"<C> {Ch:.2f}->{Cd:.2f} {v[2] / 1e3:.2f}k (x{v[2] / v[1]:.3f}) -> design {v[3] / 1e3:.2f}k "
              f"(x{v[3] / v[2]:.3f}; total x{v[3] / v[0]:.3f})")
    else:
        print(f"{name} ({registry.partner(name)}): 1-V {1 - v[0]:.4e} -> beta {1 - v[1]:.4e} -> <C> {Ch:.2f}->{Cd:.2f} "
              f"{1 - v[2]:.4e} -> design {1 - v[3]:.4e}")
(HERE / 'pairs.json').write_text(json.dumps(out, indent=1))
print('wrote', HERE / 'pairs.json')
