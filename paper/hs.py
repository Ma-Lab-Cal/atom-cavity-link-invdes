"""The paper's numbers (CPU) -> hs.json: designs A-F (each the best iterate of an L-BFGS run started from a hand-tuned
cavity), the hand-tuned cavities (the designs' baselines and starts), and the designs started from the uncut cavity
(Supplement 1, Section S8, A'-F') with the uncut cavity itself.

    designs   v7_handstart99_k12 (A, V >= 0.99), v7_handstart97_k9 (B, 0.97), v7_handstart95_k8 (C, 0.95),
              v7_handstart_r10k_k12 (D, R = 1e4 /s), v7_handstart_r50k_k9 (E, 5e4), v7_handstart_r100k_k7 (F, 1e5):
              the checkpoint of the best iterate (designs/checkpoints/), its v5 dump and the run's campaign.log
              (data/runs/<run>/)
    hand      the uncut cavity with front cells 4..k-1 removed (n = k - 4 periods), each re-pinned onto D2 and scored
              once (runs v7_hand_k<k>): the baselines k12 (n = 8: A, D), k9 (n = 5: B, E), k8 (n = 4: C), k6 (n = 2:
              F), and k7 (n = 3), where the run of F started; each design run's it0 reproduces its start
    uncut     the six targets optimized from the uncut cavity (runs v7_gds120_*_mfs80_dftwq_32_15) and the uncut cavity
              (their it0)
For every device, on the objective's own cloud (ObjectiveV6 as in the runs): the figures of merit, the pair rate at
each visibility threshold, the visibility at each rate, the visibility-rate curve, the layout and the fabrication
audit; for the designs also the run (each run's own objective over its accepted iterates, at registry.ETA_FIB:
traces.py); and the timing of one
excitation at design A's cloud-mean cooperativity and linewidth (Fig. 1b, exact two-level atom + cavity).

    python hs.py
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent / 'rule'))
from registry import (DES, ETA_FIB, HANDS, RUN_ETA_FIB, RUNS, UNCUT, UNCUT_SEED, X_SHIFT, checkpoint, dump_path,  # noqa: E402
                      partner, start, tload)
from atomcavity.analysis import design_layout, fab_audit  # noqa: E402
from atomcavity.geometry import parse_cells  # noqa: E402
from rule import cloud, moments, o  # noqa: E402

HERE = Path(__file__).resolve().parent
T_GRID = np.geomspace(1e-12, 30e-9, 1500)
THRESHOLDS, RATES = (0.99, 0.97, 0.95), (1e4, 5e4, 1e5)
ACCEPTED = ('START', 'ACCEPT', 'RESTART', 'ANCHOR', 'REBASE')     # the events that move the run's iterate (optimize.py)
ROW_R = re.compile(r'^\[ *(\d+)\|lbfgs \] R= *([0-9.]+)k/s .* loss=(\S+) +(feas|INFEAS) +([A-Z_]+)')
ROW_V = re.compile(r'^\[ *(\d+)\|lbfgs \] V=([0-9.]+) +R= *([0-9.]+)k/s .* loss=(\S+) +(feas|INFEAS) +([A-Z_]+)')


def design_files(name):
    """(checkpoint, v5 dump, campaign log) of design name ('A'..'F' or 'A_from_uncut'..)."""
    run = UNCUT[name[0]] if name.endswith('_from_uncut') else DES[name][0]
    return checkpoint(name), dump_path(name), RUNS / run / 'campaign.log'


def hand_files(k):
    return checkpoint(f'k{k}'), dump_path(f'k{k}')


def traj(kind, log):
    """The run's accepted iterates: it, loss, feasible, event and R (1e3 /s; with kind 'R' also V)."""
    rx = ROW_V if kind == 'R' else ROW_R
    rows, ended = {}, False
    for line in Path(log).read_text().splitlines():
        m = rx.match(line)
        if m and m.groups()[-1] in ACCEPTED:
            g = m.groups()
            r = dict(it=int(g[0]), loss=float(g[-3]), feasible=g[-2] == 'feas', event=g[-1])
            r.update(V=float(g[1]), R=float(g[2])) if rx is ROW_V else r.update(R=float(g[1]))
            rows[r['it']] = r                                   # a resumed iteration overwrites its earlier copy
        if line.startswith('RESUMED'):                          # a stop that was reopened is not the end
            ended = False
        ended |= '===== DONE' in line
    return [rows[k] for k in sorted(rows)], ended


def run_traj(kind, log, run):
    """traj at the paper's eta_fib: the max-rate runs' rates scale as eta_fib^2 (their windows do not change); the
    fixed-rate runs' visibilities come from traces.json (traces.py)."""
    t, ended = traj(kind, log)
    if kind == 'V':
        for r in t:
            r['R'] *= (ETA_FIB / RUN_ETA_FIB) ** 2
    elif ETA_FIB != RUN_ETA_FIB:
        tr = {r['it']: r for r in json.loads((HERE / 'traces.json').read_text())[run]}
        for r in t:
            r.update(V=tr[r['it']]['V'], R=tr[r['it']]['R'], feasible=tr[r['it']]['feasible'])
    return t, ended


def curve(prep):
    _, _, _, k, D = prep
    with torch.no_grad():
        res = [o._counts(k, D, torch.tensor(T, dtype=torch.float64)) for T in T_GRID]
    Nr = np.array([float(nr) for nr, _ in res]); V = np.array([float(ni / nr) for nr, ni in res])
    return 2 * Nr / o.T_att, np.maximum.accumulate(V[::-1])[::-1]     # rate, best visibility of a window reaching it


def score(d):
    """Figures of merit of one v5 dump at every target (the objective as the runs evaluated it)."""
    args = (torch.as_tensor(d['C']), d['coords'], d['beta'], d['kappa'], d['pos'], d['w'])
    a = d['aux']
    R_at, V_at = {}, {}
    o.P['R_floor'] = None
    for vt in THRESHOLDS:
        o.P['V_target'] = vt
        with torch.no_grad():
            _, Rt, at = o(*args)
        R_at[str(vt)] = dict(R_k=float(Rt) / 1e3, T_w_ns=at['T_w_ns'], kept=at['kept'], feasible=bool(at['feasible']))
    eta = at['eta_mean']                                     # at the paper's eta_fib (the dump's aux has the run's)
    for rf in RATES:
        o.P['R_floor'], o.P['V_target'] = rf, 0.99
        with torch.no_grad():
            _, _, at = o(*args)
        ok = bool(at['feasible'])
        V_at[f'{rf:.0e}'] = dict(V=at['V_at_Tw'] if ok else None, T_w_ns=at['T_w_ns'] if ok else None,
                                 kept=at['kept'] if ok else None, feasible=ok)
    o.P['R_floor'] = None
    prep = cloud(d)
    mo = moments(prep)
    R, Vb = curve(prep)
    tw = d.get('tweezer_aux') or {}
    fom = dict(V_max=a['V_max'], Q=a['Q'], kappa_GHz=a['kappa_tot_2pi_GHz'], beta=a['beta'], g_GHz=a['g_center_2pi_GHz'],
               C_center=a['C_center'], C_mean=a['C_mean'], sigma_r=mo['sigma_r'], eta=eta, q=a['q_mean'],
               dark=a['dark_mean'], fourg_over_kappa=a.get('fourg_over_kappa'), trap_uK=tw.get('depth_uK'),
               trap_sigma_nm=tw.get('sigma_nm'), trap_z_nm=tw.get('z_nm'))
    # the objective's own V_max at T -> 0 and the reduced model need the full curve: check the dump's V_max
    assert abs(Vb.max() - a['V_max']) < 2e-5, (Vb.max(), a['V_max'])
    return dict(fom=fom, R_at=R_at, V_at=V_at, R=R.tolist(), Vbest=Vb.tolist())


def layout(theta, k, cx):
    keep = parse_cells(f'{k}-69')
    return design_layout(theta, keep, X_SHIFT[k], cx), {a: float(b) for a, b in fab_audit(theta, keep, X_SHIFT[k]).items()}


def timing(C, kappa_2pi_GHz, tp=120e-12, nf=3):
    """Cavity output rate (s^-1) after a resonant Gaussian pi pulse of intensity FWHM tp, from the atom's ground state."""
    gam = 2 * math.pi * 6.0666e6; kap = 2 * math.pi * kappa_2pi_GHz * 1e9; g = math.sqrt(C * kap * gam / 4)
    om = lambda t: math.pi / (tp * math.sqrt(math.pi / (2 * math.log(2)))) * math.exp(-2 * math.log(2) * t * t / tp ** 2)
    a = np.diag(np.sqrt(np.arange(1, nf)), 1); sm = np.array([[0, 1], [0, 0]])       # sm = |g><e| (basis g, e)
    A = np.kron(np.eye(2), a); S = np.kron(sm, np.eye(nf))
    H0 = g * (A.T @ S + S.T @ A); HD = 0.5 * (S + S.T)
    Ls = [math.sqrt(kap) * A, math.sqrt(gam) * S]

    def rhs(t, y):
        r = y.reshape(2 * nf, 2 * nf); H = H0 + om(t) * HD
        d = -1j * (H @ r - r @ H)
        for L in Ls:
            d += L @ r @ L.T - 0.5 * (L.T @ L @ r + r @ L.T @ L)
        return d.ravel()
    r0 = np.zeros((2 * nf, 2 * nf), complex); r0[0, 0] = 1
    ts = np.linspace(-4 * tp, max(4e-9, 10 / (gam * (1 + C))), 40000)     # to ten lifetimes of the atom
    sol = solve_ivp(rhs, (ts[0], ts[-1]), r0.ravel(), t_eval=ts, rtol=1e-9, atol=1e-11, method='DOP853')
    n = np.einsum('ij,tji->t', A.T @ A, sol.y.T.reshape(-1, 2 * nf, 2 * nf)).real
    tg = 3 * tp / (2 * math.sqrt(math.log(2)))
    rate = kap * n; tot = np.trapz(rate, ts); before = np.trapz(rate[ts < tg], ts[ts < tg])
    print(f'timing: C {C:.2f}, kappa/2pi {kappa_2pi_GHz:.2f} GHz: {tot:.4f} photons, {before / tot * 100:.1f}% before the '
          f'gate at {tg * 1e12:.1f} ps')
    return dict(t_ps=(ts * 1e12).tolist(), pulse=[om(t) ** 2 / om(0) ** 2 for t in ts], rate=rate.tolist(),
                gate_ps=tg * 1e12, tp_ps=tp * 1e12, before=before / tot, C=C, kappa_2pi_GHz=kappa_2pi_GHz)



def main():
    out = dict(designs={}, hand={}, uncut={})
    for name, (run, k, (kind, tgt), col, mk) in DES.items():
        ckf, v5f, logf = design_files(name)
        ck, d = tload(ckf), tload(v5f)
        it = int(ck['iter'])
        t, ended = run_traj(kind, logf, run)
        assert t[-1]['it'] == it or not ended, (name, t[-1]['it'], it)            # the design is the last accept
        s = score(d)
        if kind == 'V':                     # the run's own score, at the paper's eta_fib
            R_run = d['aux']['R_per_s'] * (ETA_FIB / RUN_ETA_FIB) ** 2
            assert abs(s['R_at'][str(tgt)]['R_k'] * 1e3 - R_run) <= 1e-6 * R_run, name
        elif ETA_FIB == RUN_ETA_FIB:
            assert abs(s['V_at'][f'{tgt:.0e}']['V'] - d['aux']['V_at_Tw']) < 2e-6, name
        else:
            assert abs(s['V_at'][f'{tgt:.0e}']['V'] - t[-1]['V']) < 2e-6, name
        lay, fab = layout(ck['theta'], k, ck['atom_cx_eval'])
        out['designs'][name] = dict(run=run, iter=it, ended=ended, k=k, n=k - 4, partner=partner(name),
                                    start=start(name), kind=kind, target=tgt, color=col, marker=mk, traj=t, layout=lay,
                                    fab=fab, **s)
        f = s['fom']
        tv = (f"R {s['R_at'][str(tgt)]['R_k']:.2f}k at V >= {tgt}" if kind == 'V'
              else f"V {s['V_at'][f'{tgt:.0e}']['V']:.5f} at {tgt:.0e}/s")
        print(f"{name} {run} it{it:03d}{'' if ended else ' (running)'}: {tv}  Q {f['Q']:.0f} kappa {f['kappa_GHz']:.1f} "
              f"beta {f['beta']:.4f} g {f['g_GHz']:.3f} C0 {f['C_center']:.2f} <C> {f['C_mean']:.3f} sig_r "
              f"{f['sigma_r']:.3f} eta {f['eta']:.3f} q {100 * f['q']:.3f}% 1-s {100 * f['dark']:.3f}% V_max "
              f"{f['V_max']:.4f} trap {f['trap_uK']} uK {f['trap_sigma_nm']} nm; smallest feature "
              f"{min(fab['min_sx'], fab['min_sy']):.1f} gap {fab['min_gap']:.1f} rail {fab['rail']:.1f} nm")
    for h in HANDS:
        k = int(h[1:])
        ckf, v5f = hand_files(k)
        ck, d = tload(ckf), tload(v5f)
        s = score(d)
        cx = ck.get('atom_cx_eval', ck.get('atom_cx'))
        lay, fab = layout(ck['theta'], k, cx)
        out['hand'][h] = dict(k=k, n=k - 4, designs=[n for n in DES if partner(n) == h],
                              started=[n for n in DES if start(n) == h], layout=lay, fab=fab, **s)
        f = s['fom']
        print(f"hand k{k} (n = {k - 4}): R@.99/.97/.95 " + '/'.join(f"{s['R_at'][str(v)]['R_k']:.2f}" for v in THRESHOLDS)
              + "k  V@1e4/5e4/1e5 " + '/'.join(f"{x['V']:.5f}" if x['V'] else '--' for x in s['V_at'].values())
              + f"  Q {f['Q']:.0f} kappa {f['kappa_GHz']:.1f} beta {f['beta']:.4f} <C> {f['C_mean']:.3f} sig_r "
              f"{f['sigma_r']:.3f}")
    for name, run in UNCUT.items():                         # Supplement S8
        kind, tgt = DES[name][2]
        ckf, v5f, logf = design_files(f'{name}_from_uncut')
        ck, d = tload(ckf), tload(v5f)
        it = int(ck['iter'])
        t, ended = run_traj(kind, logf, run)
        s = score(d)
        lay, fab = layout(ck['theta'], 4, ck['atom_cx_eval'])
        out['uncut'][name] = dict(run=run, iter=it, ended=ended, kind=kind, target=tgt, traj=t, layout=lay, fab=fab, **s)
        f = s['fom']
        tv = (f"R {s['R_at'][str(tgt)]['R_k']:.2f}k at V >= {tgt}" if kind == 'V'
              else f"V {s['V_at'][f'{tgt:.0e}']['V']:.5f} at {tgt:.0e}/s")
        print(f"{name}' {run} it{it:03d}: {tv}  Q {f['Q']:.0f} beta {f['beta']:.4f} <C> {f['C_mean']:.3f} sig_r "
              f"{f['sigma_r']:.3f}; smallest feature {min(fab['min_sx'], fab['min_sy']):.1f} nm")
    ck, d = tload(checkpoint('uncut')), tload(dump_path('uncut'))
    s = score(d)
    lay, fab = layout(ck['theta'], 4, ck['atom_cx_eval'])
    out['uncut']['seed'] = dict(run=UNCUT_SEED, iter=int(ck['iter']), layout=lay, fab=fab, **s)
    f = s['fom']
    print(f"uncut cavity: Q {f['Q']:.0f} beta {f['beta']:.4f} <C> {f['C_mean']:.3f} q {100 * f['q']:.3f}% "
          f"V_max {f['V_max']:.4f}")
    f = out['designs']['A']['fom']                           # Fig. 1b: one excitation at design A's <C> and kappa
    out['timing'] = timing(f['C_mean'], f['kappa_GHz'])
    (HERE / 'hs.json').write_text(json.dumps(out))
    print('wrote', HERE / 'hs.json')


if __name__ == '__main__':
    main()
