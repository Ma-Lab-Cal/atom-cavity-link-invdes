"""The fixed-rate designs D-F against the rule (rows of Table S1) -> fixed_rate_scale.json

On the visibility-rate front, the highest Vbar at a rate R0 is the threshold at which R0 is the highest rate, so the rule
predicts the mean cooperativity C*(Vbar) of Eq. (S9) at the visibility each design reaches. "optimum": the mean
cooperativity at which the full model gives the highest Vbar at R0 when the design's cooperativity is scaled (C -> lam C
with beta, kappa and the distribution shape fixed), as for A-C in fig5_data.py. Needs the dumps of ../hs.py.

    python fixed_rate_scale.py
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq, minimize_scalar

from rule import C_star, Reduced, T_ATT, T_MAX, cloud, exact_curves, load, moments, registry

HERE = Path(__file__).resolve().parent
# the fixed-rate designs and their rates (registry.py)
DESIGNS = tuple((n, n, t) for n, (_, _, (kind, t), _, _) in registry.DES.items() if kind == 'R')
DESIGNS += tuple((registry.partner(n), registry.partner(n), t) for n, _, t in DESIGNS)    # and their hand-tuned baselines


def V_at_rate(counts, Rf, Tg=np.geomspace(1e-12, T_MAX, 300)):
    """Vbar of counts(T) -> (N_ref, N_int) at the narrowest window reaching the pair rate Rf (nan if none)."""
    R = np.array([2 * counts(T)[0] / T_ATT for T in Tg])
    if R[-1] < Rf:
        return float('nan')
    i = int(np.nonzero(R >= Rf)[0][0])
    lo = math.log(Tg[i - 1]) if i > 0 else math.log(1e-13)
    lT = brentq(lambda l: 2 * counts(math.exp(l))[0] / T_ATT - Rf, lo, math.log(Tg[i]), xtol=1e-12)
    nr, ni = counts(math.exp(lT))
    return ni / nr


out = {}
for name, f, Rf in DESIGNS:
    d = load(f)
    prep = cloud(d)
    Cm = moments(prep)['C_mean']
    V = V_at_rate(exact_curves(prep), Rf)
    neg = lambda ll: (lambda v: 1.0 if v != v else -v)(V_at_rate(exact_curves(cloud(d, math.exp(ll))), Rf))
    r = minimize_scalar(neg, bounds=(math.log(0.3), math.log(3.0)), method='bounded', options=dict(xatol=2e-3))
    Cb, wb = prep[0].numpy(), prep[1].numpy()
    neg_r = lambda ll: (lambda v: 1.0 if v != v else -v)(V_at_rate(Reduced(Cb * math.exp(ll), wb, d['beta']).counts, Rf))
    rr = minimize_scalar(neg_r, bounds=(math.log(0.3), math.log(3.0)), method='bounded', options=dict(xatol=2e-3))
    rr_ok = rr.fun < 1.0                    # else the reduced model reaches R0 nowhere on the scale: no optimum
    out[name] = dict(R0=Rf, C_mean=Cm, V=V, V_reduced=V_at_rate(Reduced(Cb, wb, d['beta']).counts, Rf),
                     C_star=C_star(V), lam_opt=math.exp(r.x), C_opt=Cm * math.exp(r.x), V_opt=-r.fun,
                     C_opt_reduced=Cm * math.exp(rr.x) if rr_ok else float('nan'),
                     V_opt_reduced=-rr.fun if rr_ok else float('nan'))
    o = out[name]
    print(f"{name} R0 {Rf:.0e}: <C> {Cm:.3f}  C*(Vbar {V:.5f}) {o['C_star']:.3f}  full-model optimum lam {o['lam_opt']:.3f}"
          f" -> <C> {o['C_opt']:.3f} (Vbar {o['V_opt']:.5f})  reduced own cloud {o['V_reduced']:.5f}, its optimum <C> "
          f"{o['C_opt_reduced']:.3f}")
(HERE / 'fixed_rate_scale.json').write_text(json.dumps(out, indent=1))
