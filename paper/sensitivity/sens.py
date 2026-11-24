"""Sensitivity of the figures of merit to the trap, to added loss and to the sampling (CPU) -> sens.json
(Supplement 1, Section S9). Every device keeps its simulated cavity field (the C box of its v5 dump) and tweezer
potential; only the cloud or the loss changes, and each device is scored at all six targets with the objective of
the runs (rule.o):
    temperature   the Boltzmann cloud of the simulated potential at T (the proposal widths scale as sqrt(T))
    offset        the trap displaced by a static (dx, dy) from the antinode it was placed on
    axes          sigma_C / <C> of the cloud with the motion along one or two axes only (the others at the cloud
                  mean), and the vertical decay length of C at the cloud mean
    loss          an added intrinsic loss rate omega / Q_i: kappa -> kappa + omega / Q_i, beta and C scale as
                  kappa / (kappa + omega / Q_i)
    sampling      the cloud from other scrambled Sobol sequences (seeds 1-8; the runs used seed 5), and K_C = 150
                  log-C bins instead of 75
    python sens.py [devices]      # -> sens.json (devices: A-F and every hand-tuned cut with a dump; others kept)
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm, qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'rule'))
import registry  # noqa: E402
from atomcavity.objective_v6 import tricubic, tricubic_even_y  # noqa: E402
from rule import o  # noqa: E402

THICK_UM, Z_FLOOR_UM, PROP = 0.150, 0.100, 1.5      # slab, closest approach to its top, proposal widths (optimize.py)
TARGETS = (('V', 0.99), ('V', 0.97), ('V', 0.95), ('R', 1e4), ('R', 5e4), ('R', 1e5))
TEMPS = (15.0, 50.0, 100.0, 200.0)
OFFSETS = ((0.025, 0.0), (0.050, 0.0), (0.0, 0.025), (0.0, 0.050))
Q_I = (1e4, 3e4, 1e5, 3e5)
SEEDS = tuple(range(1, 9))
F_D2 = 384.2304844685e12


def unit(seed=5, n_log2=15):
    return torch.as_tensor(norm.ppf(np.clip(qmc.Sobol(3, scramble=True, seed=seed).random_base2(n_log2), 1e-12,
                                            1 - 1e-12)), dtype=torch.float64)


def boltzmann(d, T_uK=None, seed=5):
    """(pos, w) of the device's Boltzmann cloud at T_uK, as the runs drew it (TweezerCloud.boltzmann_samples)."""
    tw = d['tweezer']
    T = float(tw['T_uK'] if T_uK is None else T_uK)
    c = torch.as_tensor(tw['proposal_center_um'], dtype=torch.float64)
    sp = PROP * torch.as_tensor(tw['curv_sigma_um'], dtype=torch.float64) * math.sqrt(T / float(tw['T_uK']))
    g = unit(seed)
    pos = c[None] + sp[None] * g
    axes = [torch.as_tensor(np.asarray(a), dtype=torch.float64) for a in tw['axes']]
    keep = pos[:, 2] >= THICK_UM / 2 + Z_FLOOR_UM
    for a, ax in enumerate(axes):
        keep &= (pos[:, a] >= ax[0]) & (pos[:, a] <= ax[-1])
    pos, g = pos[keep], g[keep]
    logw = float(tw['alpha_uK']) * tricubic(tw['I'].double(), axes, pos) / T + 0.5 * (g * g).sum(-1)
    return pos, torch.softmax(logw, 0)


def score(d, pos=None, w=None, kappa=None, beta=None, lam=1.0):
    """The device at all six targets: R (1e3 /s) at each visibility threshold, Vbar at each pair rate (None:
    infeasible), and sigma_C / <C> and <C> of its cloud."""
    args = (torch.as_tensor(d['C']).double() * lam, d['coords'], d['beta'] if beta is None else beta,
            d['kappa'] if kappa is None else kappa, d['pos'] if pos is None else pos, d['w'] if w is None else w)
    out = {}
    for kind, t in TARGETS:
        o.P['R_floor'], o.P['V_target'] = (None, t) if kind == 'V' else (t, 0.99)
        with torch.no_grad():
            _, R, at = o(*args)
        ok = bool(at['feasible'])
        out[f'{kind}{t:g}'] = (float(R) / 1e3 if ok else 0.0) if kind == 'V' else (at['V_at_Tw'] if ok else None)
    o.P['R_floor'] = None
    out.update(C_mean=at['C_mean'], sigma_r=spread(d['C'], d['coords'], args[4], args[5], lam))
    return out


def spread(C, coords, pos, w, lam=1.0):
    with torch.no_grad():
        Cs = lam * tricubic_even_y(torch.as_tensor(C).double(), [torch.as_tensor(c).double() for c in coords],
                                   torch.as_tensor(pos).double())
        w = torch.as_tensor(w).double()
        m = float((w * Cs).sum())
        return math.sqrt(float((w * (Cs - m) ** 2).sum())) / m


def axes_split(d):
    """sigma_C / <C> with the motion along the listed axes only (the others at the cloud mean)."""
    pos, w = torch.as_tensor(d['pos']).double(), torch.as_tensor(d['w']).double()
    m = (w[:, None] * pos).sum(0)
    out = {}
    for tag, free in (('xyz', (0, 1, 2)), ('x', (0,)), ('y', (1,)), ('z', (2,)), ('yz', (1, 2)), ('xz', (0, 2)),
                      ('xy', (0, 1))):
        p = m[None].repeat(len(pos), 1)
        p[:, list(free)] = pos[:, list(free)]
        out[tag] = spread(d['C'], d['coords'], p, w)
    # the vertical decay length of C at the cloud mean
    p = m[None].repeat(2, 1)
    p[:, 2] += torch.tensor([-0.01, 0.01], dtype=torch.float64)
    with torch.no_grad():
        C = tricubic_even_y(torch.as_tensor(d['C']).double(), [torch.as_tensor(c).double() for c in d['coords']], p)
    out['decay_nm'] = -20.0 / math.log(float(C[1] / C[0]))
    return out


def device(n):
    torch.set_num_threads(2)
    d = registry.dump(n)
    if 'tweezer' not in d:               # a design's best iterate: the potential from its evaluation run (v7_paper_hs<d>)
        d['tweezer'] = registry.tload(registry.RUNS / f'v7_paper_hs{n}' / 'v5_it000.pt')['tweezer']
    kap = float(d['kappa']); beta = float(d['beta'])
    assert 1e10 < kap < 1e14, kap                                # rad/s
    r = dict(nominal=score(d), axes=axes_split(d))
    # the dump's own cloud is the T = 100 uK, seed 5 one: check the reconstruction
    pos, w = boltzmann(d)
    r['recon'] = dict(n=len(pos), n_dump=len(d['pos']), score=score(d, pos, w))
    r['T'] = {f'{T:g}': score(d, *boltzmann(d, T)) for T in TEMPS}
    r['offset'] = {}
    p0 = torch.as_tensor(d['pos']).double()
    for dx, dy in OFFSETS:
        r['offset'][f'{1e3 * dx:g},{1e3 * dy:g}'] = [
            score(d, p0 + torch.tensor([s * dx, s * dy, 0.0], dtype=torch.float64)) for s in (1, -1)]
    r['loss'] = {}
    for qi in Q_I:
        ki = 2 * math.pi * F_D2 / qi
        f = kap / (kap + ki)
        r['loss'][f'{qi:g}'] = score(d, kappa=kap + ki, beta=beta * f, lam=f)
    r['seeds'] = {str(s): score(d, *boltzmann(d, seed=s)) for s in SEEDS}
    o.P['K_C'] = 150
    r['K150'] = score(d)
    o.P['K_C'] = 75
    print(n, json.dumps({k: r['nominal'][k] for k in ('V0.99', 'R10000', 'sigma_r')}), flush=True)
    return n, r


def main():
    from multiprocessing import Pool
    hands = sorted({p.parent.name.split('_')[-1] for p in registry.RUNS.glob('v7_hand_k*/v5_it000.pt')},
                   key=lambda h: -int(h[1:]))
    names = sys.argv[1:] or list(registry.DES) + hands
    out = HERE / 'sens.json'
    res = json.loads(out.read_text()) if out.exists() else {}
    with Pool(min(len(names), int(os.environ.get('SENS_PROCS', '8')))) as p:
        for n, r in p.imap_unordered(device, names):
            res[n] = r
            out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
