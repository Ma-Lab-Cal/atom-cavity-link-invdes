"""What each approximation of Eq. (S9) does to the optimal cooperativity (CPU) -> cstar_ladder.json

For designs A-C (threshold V_th) and D-F (at the visibility each reaches at its rate R0, by the duality of the front),
the optimal mean cooperativity along the design's own scale C -> lam C (shape, beta, kappa fixed):
    small     Eq. (S9) as derived without the gate: small windows, uniform cloud (C~ = <C>), t_g = 0
    gate      the same with the gate factor e^{-2 gamma (1 + C) t_g} on the pair rate:
              1 / [C (1 + C)] = e1 / (2 B) + 2 gamma t_g,  B = 1 - V_th - e0 - e1 C
    weight    and with the coincidence weighting of the per-atom errors, e1 C~ = e1 k <C>, k = C~ / <C> of the design
    window    and with the finite window, at the design's own x = gamma (1 + <C>) T* (rule.C_star_window, Eq. S9)
    reduced   the reduced model itself (finite window, the design's cloud, the gate), numerical optimum; also with t_g = 0
    full      the full model (the objective), numerical optimum
    design    the design's own <C>
C~ is the mean cooperativity over the coincidences at zero delay (fig5_data.py, panel b).

    python cstar_ladder.py
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq, minimize_scalar

from rule import GAM, K, T_ATT, T_G, T_MAX, C_star, C_star_gate, C_star_window, Reduced, V_at_rate, at_threshold, cloud, exact_curves, load, moments, registry

HERE = Path(__file__).resolve().parent
RULE = json.loads((HERE / 'rule.json').read_text())
FRS = json.loads((HERE / 'fixed_rate_scale.json').read_text())


def C_tilde(prep):
    Cb, wb = prep[0].numpy(), prep[1].numpy()
    G = GAM * (1 + Cb); ph = wb * Cb / (1 + Cb) * np.exp(-G * T_G)
    W = ph[:, None] * ph[None, :] * 2 * G[:, None] * G[None, :] / (G[:, None] + G[None, :])
    return float((W * (Cb[:, None] + Cb[None, :]) / 2).sum() / W.sum())


def reduced_opt(d, kind, x, tg, m0):
    """numerical optimum of the reduced model along C -> lam C: kind 'V' (rate at V_th = x) or 'R' (Vbar at R0 = x)"""
    def neg(ll):
        p = cloud(d, math.exp(ll))
        red = Reduced(p[0].numpy(), p[1].numpy(), d['beta'], tg=tg)
        if kind == 'V':
            return -at_threshold(red.counts, x)[1]
        v = V_at_rate(red.counts, x)
        return 1.0 if v != v else -v
    r = minimize_scalar(neg, bounds=(math.log(0.4), math.log(2.5)), method='bounded', options=dict(xatol=2e-3))
    return math.exp(r.x) * m0


out = {}
for name in ('A', 'B', 'C', 'D', 'E', 'F'):
    d = load(name)
    if name in 'ABC':
        V = registry.target(name)[1]; kind, x = 'V', V
        full = RULE['designs'][name]['scale_opt']['exact']['C_opt']
    else:
        V = FRS[name]['V']; kind, x = 'R', registry.target(name)[1]
        full = FRS[name]['C_opt']
    p = cloud(d); m0 = moments(p)['C_mean']; ct = C_tilde(p); k = ct / m0
    ex = exact_curves(p)
    Ts = (at_threshold(ex, x)[2] if kind == 'V' else
          math.exp(brentq(lambda l: 2 * ex(math.exp(l))[0] / T_ATT - x, math.log(1e-12), math.log(T_MAX), xtol=1e-12)))
    xw = GAM * (1 + m0) * Ts
    r = dict(V=V, C_mean=m0, C_tilde=ct, k=k, small=C_star(V), gate=C_star_gate(V), weight=C_star_gate(V, k=k), T_star_ns=Ts * 1e9, x=xw, window=C_star_window(V, xw, k=k),
             reduced_nogate=reduced_opt(d, kind, x, 0.0, m0), reduced=reduced_opt(d, kind, x, T_G, m0), full=full,
             design=m0)
    # the full model at Eq. (S9) with the gate (the design's shape scaled to <C> = C*): what following the rule costs
    lam = r['gate'] / m0
    pc = cloud(d, lam)
    if kind == 'V':
        r.update(R_design=at_threshold(exact_curves(p), x)[1], R_at_Cstar=at_threshold(exact_curves(pc), x)[1])
    else:
        r.update(V_design=V_at_rate(exact_curves(p), x), V_at_Cstar=V_at_rate(exact_curves(pc), x))
    # share of the budget 1 - V used by the per-atom errors at C*, and the ceiling limit of Eq. (S6)
    r.update(share_per_atom=(K['e0'] + K['e1'] * r['gate']) / (1 - V), C_ceiling=(1 - V - K['e0']) / K['e1'])
    out[name] = r
    print(f"{name} (V {V:.4f}, C~/<C> {k:.3f}, x {xw:.2f}): small {r['small']:.3f}  gate {r['gate']:.3f}  weight {r['weight']:.3f}  window {r['window']:.3f}  "
          f"reduced t_g=0 {r['reduced_nogate']:.3f}  reduced {r['reduced']:.3f}  full {r['full']:.3f}  design {m0:.3f}")
    print(f"   per-atom share of 1 - V at C* {100 * r['share_per_atom']:.1f}%, ceiling limit {r['C_ceiling']:.2f} "
          f"({r['C_ceiling'] / r['gate']:.2f} x C*); full model at C*: " +
          (f"R {r['R_at_Cstar'] / 1e3:.2f}k vs design {r['R_design'] / 1e3:.2f}k ({100 * (r['R_at_Cstar'] / r['R_design'] - 1):+.1f}%)"
           if kind == 'V' else f"Vbar {r['V_at_Cstar']:.5f} vs design {r['V_design']:.5f}"))
(HERE / 'cstar_ladder.json').write_text(json.dumps(out, indent=1))
print('wrote', HERE / 'cstar_ladder.json')
