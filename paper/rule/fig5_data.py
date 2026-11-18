"""Fig. S1 data (CPU): the design rule against the exact objective -> fig5.json.

    a   pair rate at each design's threshold along its cooperativity scale C -> lambda C (C shape over the cloud, beta
        and kappa fixed): exact objective and reduced model
    b   visibility ceiling Vbar(T -> 0) of the designs and the hand-tuned cuts (exact) against their mean cooperativity over the
        coincidences at zero delay, and the reduced model's ceiling for a uniform C, [(1 - q) s]^2
    c   highest visibility at a fixed pair rate from the reduced model (best lambda), on the C shapes of A, B and C;
        fig5.py adds the designs D-F at their target rates (from ../hs.json)

    python fig5_data.py
"""
import json
import math

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from rule import (DUMPS, GAM, HERE, K, T_ATT, T_G, T_MAX, C_star_gate, Reduced, at_threshold, cloud, exact_curves, load,
                  moments, registry)


def V_at_rate(counts, Rf, Tg=np.geomspace(1e-12, T_MAX, 300)):
    R = np.array([2 * counts(T)[0] / T_ATT for T in Tg])
    if R[-1] < Rf:
        return float('nan')
    i = int(np.nonzero(R >= Rf)[0][0])
    lo = math.log(Tg[i - 1]) if i > 0 else math.log(1e-13)
    lT = brentq(lambda l: 2 * counts(math.exp(l))[0] / T_ATT - Rf, lo, math.log(Tg[i]), xtol=1e-12)
    nr, ni = counts(math.exp(lT))
    return ni / nr


out = dict(K=K, C_star={str(v): C_star_gate(v) for v in (0.95, 0.97, 0.99)}, a={}, b={}, c={})   # Eq. (S9), gated
for name in ('A', 'B', 'C'):
    d = load(name); vt = DUMPS[name][1]; m0 = moments(cloud(d))['C_mean']
    lams = np.geomspace(0.35, 2.6, 23)
    Re, Rr = [], []
    for lam in lams:
        p = cloud(d, lam)
        Re.append(at_threshold(exact_curves(p), vt)[1])
        Rr.append(at_threshold(Reduced(p[0].numpy(), p[1].numpy(), d['beta']).counts, vt)[1])
        print(f'a {name} lambda {lam:.3f}: R exact {Re[-1] / 1e3:.2f}k rule {Rr[-1] / 1e3:.2f}k')
    out['a'][name] = dict(V_th=vt, C_mean=m0, C=(lams * m0).tolist(), R_exact=Re, R_rule=Rr)

for name in tuple(registry.DES) + registry.HANDS:            # the designs and the hand-tuned cuts they start from
    d = load(name); p = cloud(d)
    Cb, wb = p[0].numpy(), p[1].numpy()
    # mean C over the coincidences at zero delay: pair weight w_i w_j eta_i eta_j e^{-(G_i+G_j) t_g} 2 G_i G_j/(G_i+G_j)
    G = GAM * (1 + Cb); ph = wb * Cb / (1 + Cb) * np.exp(-G * T_G)
    W = ph[:, None] * ph[None, :] * 2 * G[:, None] * G[None, :] / (G[:, None] + G[None, :])
    nr, ni = exact_curves(p)(1e-12)
    out['b'][name] = dict(C_tilde=float((W * (Cb[:, None] + Cb[None, :]) / 2).sum() / W.sum()),
                          C_mean=float((wb * Cb).sum()), V0=ni / nr, V0_rule=Reduced(Cb, wb, d['beta']).V(1e-12))
    print(f"b {name}: C~ {out['b'][name]['C_tilde']:.3f} V(0) exact {ni / nr:.5f}")
Cl = np.geomspace(0.05, 100, 200)
out['b']['line'] = dict(C=Cl.tolist(), V=(((1 - K['a'] * (1 + Cl)) * (1 - K['s0'] - K['s1'] * Cl)) ** 2).tolist())

Rg = np.geomspace(1e3, 1.0e5, 15)
for name in ('A', 'B', 'C'):
    d = load(name); p0 = cloud(d); Cb0, wb0 = p0[0].numpy(), p0[1].numpy(); m0 = (wb0 * Cb0).sum()
    Vs, Cs = [], []
    for Rf in Rg:
        f = lambda ll: (lambda v: 1.0 if v != v else -v)(V_at_rate(Reduced(Cb0 * math.exp(ll), wb0, d['beta']).counts, Rf))
        r = minimize_scalar(f, bounds=(math.log(0.02 / m0), math.log(60 / m0)), method='bounded', options=dict(xatol=2e-3))
        Vs.append(-r.fun); Cs.append(m0 * math.exp(r.x))
        print(f'c shape {name} R {Rf / 1e3:.1f}k: V {-r.fun:.5f} at <C> {Cs[-1]:.3f}')
    out['c'][name] = dict(R=Rg.tolist(), V=Vs, C_opt=Cs)
(HERE / 'fig5.json').write_text(json.dumps(out))
print('wrote', HERE / 'fig5.json')
