"""The effective visibility against the Barrett-Kok fidelity of a time-bin link (CPU) -> bk_check.json

For designs A-F and their hand-tuned baselines and starts (registry.py), on each device's own cloud:
    HOM     Vbar(T) and R_pair(T) of the paper's objective (ObjectiveV6, coincidences |t1 - t2| <= T)
    BK      the Barrett-Kok fidelity F(T) and herald rate R_BK(T) of atomcavity.objective_bk (two rounds with a spin
            flip, one click per round, detectors open [t_g, t_g + T] in each round; photons scattered by the dark atom
            and detected (counted as false heralds, fidelity 0), pumping out of the qubit states and every which-path
            jump included), from the table data/bk_tp120_gate3sigma_field.npz
Compared at each device's operating point (the window T* of its target: the widest with Vbar >= V_th for A-C, the
narrowest reaching R0 for D-F; the hand-tuned cuts at every target): (1 + Vbar)/2 against F at the BK
window that keeps the same fraction of heralds as T* keeps coincidences, and the same F with the dark atom's detected
photons removed (ell = 0), which separates the false heralds from the rest; the same at the 30-ns window, where both
acceptance rules keep nearly every click; and through the rates, for every device
and target: R_BK at F >= (1 + V_th)/2 against R/2, and F at R_BK = R0/2 against (1 + Vbar(R0))/2 (a BK attempt is two
rounds: R_BK = R_pair/2 for the widest windows).

    python bk_check.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from atomcavity.objective_bk import ObjectiveBK  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / 'rule'))
from rule import T_ATT, T_MAX, at_threshold, cloud, exact_curves  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import registry  # noqa: E402
TARGETS = (('V', 0.99), ('V', 0.97), ('V', 0.95), ('R', 1e4), ('R', 5e4), ('R', 1e5))
DES = {n: (registry.dump_path(n), registry.target(n)) for n in registry.DES}
DES.update({k: (registry.dump_path(k), None) for k in registry.HANDS})
bk = ObjectiveBK(dict(t_p_ps=120.0, gate='3sigma_field', T_att_us=5.0, T_w_max_ns=30.0, eta_fib=registry.ETA_FIB))
T_LO = float(bk.table.T[1])                    # 10.4 ps: the table's first window


def bk_curves(d, leak=True):
    k = bk.prepare(torch.as_tensor(d['C']).double(), d['coords'], d['beta'], d['kappa'], d['pos'], d['w'])
    if not leak:
        k['n'] = dict(k['n'], ell=torch.zeros_like(k['n']['ell']))

    def f(T):
        with torch.no_grad():
            Ph, Nm = bk.at(k, torch.tensor(float(T), dtype=torch.float64))
        return float(Nm / Ph), float(Ph) / T_ATT
    return f


def solve_log(fun, target, lo, hi):
    """T in [lo, hi] with fun(T) = target (fun monotone on the bracket), by bisection in ln T."""
    return math.exp(brentq(lambda l: fun(math.exp(l)) - target, math.log(lo), math.log(hi), xtol=1e-10))


def widest(fun, target, Tg, vals):
    """widest window on the grid (refined) with fun >= target; None if none"""
    ok = np.nonzero(vals >= target)[0]
    if not len(ok):
        return None
    i = int(ok[-1])
    return T_MAX if i == len(Tg) - 1 else solve_log(fun, target, Tg[i], Tg[i + 1])


out = {}
for name, (path, own) in DES.items():
    d = torch.load(path, map_location='cpu', weights_only=False)
    hom = exact_curves(cloud(d))
    V_of = lambda T: (lambda nr, ni: ni / nr)(*hom(T))
    Rp_of = lambda T: 2 * hom(T)[0] / T_ATT
    bkc, bk0 = bk_curves(d), bk_curves(d, leak=False)
    F_bk, R_bk = (lambda T: bkc(T)[0]), (lambda T: bkc(T)[1])
    Tg = np.geomspace(T_LO, T_MAX, 120)
    Vs = np.array([V_of(T) for T in Tg]); Fs = np.array([F_bk(T) for T in Tg]); Rbs = np.array([R_bk(T) for T in Tg])
    Rp_max, Rbk_max = Rp_of(T_MAX), R_bk(T_MAX)
    r = dict(own=own, V_small=float(V_of(1e-12)), V_max=float(Vs.max()), F_max=float(Fs.max()),
             F_max_noleak=float(max(bk0(T)[0] for T in Tg)), R_pair_max=Rp_max, R_bk_max=Rbk_max,
             full=dict(half_1pV=(1 + V_of(T_MAX)) / 2, F=F_bk(T_MAX), F_noleak=bk0(T_MAX)[0]), targets={})
    for kind, x in TARGETS:
        t = {}
        if kind == 'V':
            _, R_at, Ts = at_threshold(hom, x)
            if R_at > 0:
                t.update(T_star_ns=Ts * 1e9, V=x, R=R_at)
            Tf = widest(F_bk, (1 + x) / 2, Tg, Fs)
            t.update(R_half=R_at / 2, R_bk_at_F=R_bk(Tf) if Tf else 0.0)
        else:
            if Rp_max >= x:
                Ts = solve_log(Rp_of, x, 1e-12, T_MAX)
                t.update(T_star_ns=Ts * 1e9, V=V_of(Ts), R=x)
            if Rbk_max >= x / 2:
                Tf = solve_log(R_bk, x / 2, T_LO, T_MAX)
                t.update(F_at_R=F_bk(Tf), F_at_R_noleak=bk0(Tf)[0])
        if 'T_star_ns' in t:
            kept = Rp_of(t['T_star_ns'] * 1e-9) / Rp_max
            Tb = solve_log(lambda T: R_bk(T) / Rbk_max, kept, T_LO, T_MAX)
            t.update(kept=kept, half_1pV=(1 + t['V']) / 2, F_at_kept=F_bk(Tb), F_at_kept_noleak=bk0(Tb)[0],
                     T_bk_kept_ns=Tb * 1e9)
        r['targets'][f'{kind}{x:g}'] = t
    out[name] = r
    line = (f"{name:8s} ceil (1+V(0))/2 {(1 + r['V_small']) / 2:.5f}  max (1+Vmax)/2 {(1 + r['V_max']) / 2:.5f} "
            f"F_max {r['F_max']:.5f} (no leak {r['F_max_noleak']:.5f}) | 30 ns: (1+V)/2 {r['full']['half_1pV']:.5f} "
            f"F {r['full']['F']:.5f} (no leak {r['full']['F_noleak']:.5f})")
    if own:
        t = r['targets'][f'{own[0]}{own[1]:g}']
        line += (f" | own target: (1+V)/2 {t['half_1pV']:.5f}  F_BK(kept {t['kept']:.2f}) {t['F_at_kept']:.5f} "
                 f"(no leak {t['F_at_kept_noleak']:.5f})")
    print(line)
    print('          R_BK at F>=(1+Vth)/2 vs R/2 (k/s): ' + '  '.join(
        f"{x}: {r['targets'][f'V{x:g}']['R_bk_at_F'] / 1e3:.2f}/{r['targets'][f'V{x:g}']['R_half'] / 1e3:.2f}"
        for x in (0.99, 0.97, 0.95))
        + ' | F_BK at R0/2 vs (1+V)/2: ' + '  '.join(
        f"{x:.0e}: {r['targets'][f'R{x:g}'].get('F_at_R', float('nan')):.5f}/"
        f"{r['targets'][f'R{x:g}'].get('half_1pV', float('nan')):.5f}" for x in (1e4, 5e4, 1e5)))
(HERE / 'bk_check.json').write_text(json.dumps(out, indent=1))
print('wrote', HERE / 'bk_check.json')
