"""Offline analysis of evaluated designs: window curves, trade-off, residual detuning, geometry and fab audit.

The optimizer can dump the exact inputs of the pair-rate objective (``--dump_v5``): the cooperativity box C, its
coordinates, beta, kappa and the simulated cloud. The functions here re-evaluate those inputs with the same cloud,
binning and kernels as :class:`ObjectiveV5`, so every number is the one the optimizer saw:

    curves(d, V)            V(T_w), R_pair(T_w), the ceiling V(0), T_w* and R at visibility threshold V
    tradeoff(d)             the visibility-rate trade-off: the best V among windows whose rate reaches R
    at_rate(d, R0)          the visibility at pair rate R0 (the reversed target, ``--R_floor``)
    detuned(d, V, dA, dB)   R with the two nodes' cavities detuned from the atom by dA and dB (rad/s)

plus readers for the optimizer's checkpoints and log, the layout of a design relative to its trap, and the
fabrication audit of a layout.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from .objective import GAMMA, XI_PIPELINE, ObjectiveV5, trilinear, trilinear_setup

# Operating point of the earlier v5 objective (80-ps pulse; the paper's objective is objective_v6.ObjectiveV6, set
# up from each run's own flags); the objective's V_target is passed per call
PAPER_POINT = dict(T_uK=100.0, T_att_us=5.0, t_p_ps=80.0, T_w_max_ns=30.0, eta_fib=0.99, n_sobol_log2=15,
                   z0_nm=204.0, f_x_kHz=149.96, f_y_kHz=200.93, f_z_kHz=600.84, emit_cycle=False)
_objs = {}


# ── re-evaluating dumped objective inputs ────────────────────────────────────────────────────────────────────────
def objective(V, **kw):
    """The (cached) ObjectiveV5 at that operating point with threshold V; ``kw`` overrides parameters."""
    key = (V, tuple(sorted(kw.items())))
    if key not in _objs:
        _objs[key] = ObjectiveV5(dict(PAPER_POINT, V_target=V, **kw), device='cpu')
    return _objs[key]


def cloud(o, d):
    """Cooperativity at the Sobol samples of the dumped cloud (widths and centre shift as simulated)."""
    S = o.S if d.get('sigma_um') is None else \
        o.S_unit * torch.as_tensor(d['sigma_um'], dtype=torch.float64).reshape(1, 3)
    if d.get('center_shift_um') is not None:
        S = S + torch.as_tensor(d['center_shift_um'], dtype=torch.float64).reshape(1, 3)
    pts = torch.stack([S[:, 0], S[:, 1].abs(), S[:, 2]], 1)
    coords = [torch.as_tensor(c, dtype=torch.float64) for c in d['coords']]
    idx, wts = trilinear_setup(coords, pts)
    C = torch.as_tensor(d['C'], dtype=torch.float64) * (o.P['xi'] / XI_PIPELINE)
    return trilinear(C, idx, wts).clamp(min=1e-9), S


def binned(o, C_n):
    """Bin the samples in ln C on the objective's fixed edges with linear weights: (C per bin, weight per bin)."""
    P = o.P; KC = int(P['K_C_fixed']); lo, hi = float(P['lnC_lo']), float(P['lnC_hi'])
    lnC = torch.log(C_n); n = C_n.numel()
    t = ((lnC - lo) / ((hi - lo) / KC)).clamp(0.0, KC - 1e-6)
    i0 = t.floor().clamp(0, KC - 2).long(); fr = (t - i0.to(t.dtype)).clamp(0.0, 1.0)
    z = torch.zeros(KC, dtype=torch.float64)
    wb = z.scatter_add(0, i0, (1 - fr) / n).scatter_add(0, i0 + 1, fr / n)
    wC = z.clone().scatter_add(0, i0, (1 - fr) * C_n / n).scatter_add(0, i0 + 1, fr * C_n / n)
    m = wb > 1e-12
    return wC[m] / wb[m], wb[m]


def _window(o, k, Vt, T_grid):
    """V and N_ref on T_grid, the ceiling V(0), and T_w* (scan + bisection) with its rate R."""
    with torch.no_grad():
        res = [o._counts(k, torch.tensor(T)) for T in T_grid]
        V = np.array([float(nn / nr) for nr, nn in res]); Nr = np.array([float(nr) for nr, nn in res])
        nr0, nn0 = o._counts(k, torch.tensor(1e-18)); Vc = float(nn0 / nr0)
    ok = np.nonzero(V >= Vt)[0]
    if Vc < Vt or len(ok) == 0:
        return V, Nr, Vc, 0.0, 0.0
    i = ok[-1]
    if i == len(T_grid) - 1:
        T = T_grid[-1]
    else:
        lo, hi = T_grid[i], T_grid[i + 1]
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            nr, nn = o._counts(k, torch.tensor(mid))
            if float(nn / nr) >= Vt:
                lo = mid
            else:
                hi = mid
        T = 0.5 * (lo + hi)
    nr = float(o._counts(k, torch.tensor(T))[0])
    return V, Nr, Vc, T, 2 * nr / o.T_att


def curves(d, V=0.99, T_grid=None, m=1.0, **kw):
    """Window curves of a dumped design at threshold V, optionally with the waveguide decay rate scaled by m.

    Returns a dict: T (s), V(T), Rpair(T) (1/s), Vceil = V(0), Tstar (s), R (1/s), the per-sample C, kappa (rad/s),
    beta, and the cloud averages eta and e2 (re-excitation probability).
    """
    o = objective(V, **kw)
    C_n, _ = cloud(o, d)
    k0, b0 = float(d['kappa']), float(d['beta'])
    kwg, ki = b0 * k0, (1 - b0) * k0
    kap = ki + m * kwg
    Cb, wb = binned(o, C_n * k0 / kap)
    k = o._kernels(Cb, wb, torch.tensor(m * kwg / kap, dtype=torch.float64), torch.tensor(kap, dtype=torch.float64))
    T_grid = np.geomspace(1e-12, 30e-9, 160) if T_grid is None else T_grid
    Vs, Nr, Vc, T, R = _window(o, k, V, T_grid)
    return dict(T=T_grid, V=Vs, Rpair=2 * Nr / o.T_att, Vceil=Vc, Tstar=T, R=R, C=(C_n * k0 / kap).numpy(),
                kappa=kap, beta=m * kwg / kap, eta=float((wb * k['eta']).sum()), e2=float((wb * k['e2']).sum()))


def tradeoff(d, T_grid=None, **kw):
    """Visibility-rate trade-off of a dumped design, the window swept over (0, 30 ns].

    Returns a dict: T (s), R (1/s, grows with the window), V(T), and Vbest, the highest visibility among the windows
    whose rate reaches R (the trade-off curve).
    """
    c = curves(d, 0.99, T_grid=np.geomspace(1e-12, 30e-9, 1500) if T_grid is None else T_grid, **kw)
    return dict(T=c['T'], R=c['Rpair'], V=c['V'], Vbest=np.maximum.accumulate(c['V'][::-1])[::-1])


def at_rate(d, R0, **kw):
    """The objective with the reversed target (``R_floor``) on a dumped design: the visibility in the narrowest window
    whose pair rate reaches R0 (1/s). Returns the objective's diagnostics (V_at_Tw, T_w_ns, kept, feasible, ...)."""
    o = objective(0.99, R_floor=float(R0), **kw)
    opt_t = lambda t: None if t is None else torch.as_tensor(t)
    with torch.no_grad():
        return o(torch.as_tensor(d['C']), [torch.as_tensor(c) for c in d['coords']], float(d['beta']),
                 float(d['kappa']), sigma_um=opt_t(d.get('sigma_um')),
                 center_shift_um=opt_t(d.get('center_shift_um')))[2]


def _kernels_det(o, Cb, wb, beta, kappa, delta):
    """ObjectiveV5's kernels with the cavity detuned by delta (rad/s, cavity minus atom).

    Exact two-pole amplitudes (roots of (s + gamma/2)(s + kappa/2 + i delta) + g^2 = 0, c_e(0) = 1, a(0) = 0), the
    exact cavity branching kappa int|a|^2, and the re-excitation probability at the total decay rate.
    """
    P = o.P
    g = torch.sqrt((Cb * kappa * GAMMA / 4.0).clamp(min=1e-30)).to(torch.complex128)
    B = 0.5 * (GAMMA + kappa) + 1j * delta
    C0 = 0.5 * GAMMA * (0.5 * kappa + 1j * delta) + g * g
    disc = torch.sqrt(B * B - 4 * C0)
    u = torch.stack([0.5 * (-B + disc), 0.5 * (-B - disc)], -1)
    sig = torch.tensor([1.0, -1.0], dtype=torch.float64)
    Z = (-(sig[:, None] * sig[None, :]) / (u[:, :, None] + u.conj()[:, None, :])).real.sum((-2, -1))
    U = (sig[None, :] / torch.sqrt(Z.clamp(min=1e-300))[:, None]).to(u.dtype)
    p_cav = (kappa * (g.abs() ** 2) * Z / (u[:, 0] - u[:, 1]).abs() ** 2).real
    eta = beta * p_cav * P['eta_fib']
    Gtot = -2.0 * u.real.max(-1).values               # slow-pole intensity decay ~ total decay of the atom
    e2 = o.p2(Gtot * P['t_p_ps'] * 1e-12).clamp(0.0, 0.5)
    return u, U, eta, e2


def detuned(d, V, deltas_A, deltas_B, T_grid=None, **kw):
    """R when node A's cavity is detuned by dA and node B's by dB (rad/s), for each pair (dA, dB).

    Coincidences pair one emitter from each node. Returns one dict (dA, dB, Vceil, Tstar, R, eta) per pair.
    """
    o = objective(V, **kw)
    C_n, _ = cloud(o, d)
    Cb, wb = binned(o, C_n)
    kap = torch.tensor(float(d['kappa']), dtype=torch.float64)
    beta = torch.tensor(float(d['beta']), dtype=torch.float64)
    T_grid = np.geomspace(1e-12, 30e-9, 120) if T_grid is None else T_grid
    res = []
    for dA, dB in zip(deltas_A, deltas_B):
        uA, UA, eA, pA = _kernels_det(o, Cb, wb, beta, kap, dA)
        uB, UB, eB, pB = _kernels_det(o, Cb, wb, beta, kap, dB)
        u = torch.cat([uA, uB]); U = torch.cat([UA, UB]); eta = torch.cat([eA, eB]); e2 = torch.cat([pA, pB])
        w = torch.cat([wb, wb]); K = len(wb)
        a = (U[:, :, None] * U.conj()[:, None, :]).reshape(2 * K, -1)
        al = (u[:, :, None] + u.conj()[:, None, :]).reshape(2 * K, -1)
        hc = (U[:, None, :, None] * U.conj()[None, :, None, :]).reshape(2 * K, 2 * K, -1)
        hr = (u[:, None, :, None] + u.conj()[None, :, None, :]).reshape(2 * K, 2 * K, -1)
        Kpp = -(a[:, None, :, None] * a.conj()[None, :, None, :]) / (al[:, None, :, None] + al.conj()[None, :, None, :])
        Khh = -(hc[..., :, None] * hc.conj()[..., None, :]) / (hr[..., :, None] + hr.conj()[..., None, :])
        Kii = -(a[:, :, None] * a.conj()[:, None, :]) / (al[:, :, None] + al.conj()[:, None, :])
        q = 1 - e2
        W = (w * eta)[:, None] * (w * eta)[None, :] * (q[:, None] * q[None, :])
        cross = torch.zeros(2 * K, 2 * K, dtype=torch.float64); cross[:K, K:] = 1; cross[K:, :K] = 1
        W = W * cross * 0.5            # (1/2) sum over both cross blocks == the identical-node (1/2) sum_ij
        wf = 0.5 * w * e2 * eta ** 2   # per node; summed over both nodes == the identical-node doubles term
        k = dict(al=al, hr=hr, W=W, wf=wf, Kpp_m=Kpp.sum(-1), Kpp_n=Kpp.sum(-2), Khh_m=Khh.sum(-1),
                 Khh_n=Khh.sum(-2), Kii_m=Kii.sum(-1), Kii_n=Kii.sum(-2))
        Vs, Nr, Vc, T, R = _window(o, k, V, T_grid)
        res.append(dict(dA=dA, dB=dB, Vceil=Vc, Tstar=T, R=R, eta=float((torch.cat([wb, wb]) * eta).sum() / 2)))
    return res


# ── optimizer outputs ────────────────────────────────────────────────────────────────────────────────────────────
def load_dump(path):
    """A dumped set of objective inputs (``v5_*.pt``)."""
    return torch.load(path, map_location='cpu', weights_only=False)


def load_checkpoint(path):
    """A design checkpoint as a dict with 'theta' (tensors) and the trap position 'atom_cx_eval' (um, shifted frame).

    Accepts the optimizer's ``.pt`` checkpoints and the JSON design files ({"description", "dtype", "theta", ...}, as
    ``data/seed_theta.json`` and :func:`checkpoint_to_json`). A path without a suffix is tried as ``.pt``, then
    ``.json``.
    """
    p = Path(path)
    if not p.suffix:
        p = next((q for q in (p.with_suffix('.pt'), p.with_suffix('.json')) if q.exists()), p.with_suffix('.pt'))
    if p.suffix == '.json':
        d = json.loads(p.read_text())
        dt = getattr(torch, d.get('dtype', 'float32'))
        d['theta'] = {k: torch.tensor(v, dtype=dt) for k, v in d['theta'].items()}
        return d
    d = torch.load(p, map_location='cpu', weights_only=False)
    d.setdefault('atom_cx_eval', d.get('atom_cx'))
    return d


def checkpoint_to_json(ckpt, path, description=''):
    """Write a checkpoint's theta (bit-exact), iteration and trap position as a JSON design file."""
    th = ckpt['theta']
    dtypes = {str(v.dtype).replace('torch.', '') for v in th.values()}
    assert len(dtypes) == 1, dtypes
    out = dict(description=description, dtype=dtypes.pop(),
               theta={k: [float(x) for x in v.detach().cpu().reshape(-1)] for k, v in th.items()},
               iter=ckpt.get('iter'), atom_cx_eval=ckpt.get('atom_cx_eval', ckpt.get('atom_cx')))
    Path(path).write_text(json.dumps(out))


_ROW = re.compile(
    r'^\[ *(\d+)\|\w+ *\] (?:V=([0-9.]+)\s+)?R= *([0-9.]+)k/s\s+T_w\*= *([0-9.]+)ns\s+kept=([0-9.]+)\s+'
    r'V_ceil=([0-9.]+)\s+V_inf=([0-9.]+)\s+<eta>=([0-9.]+)\s+<e2>=([0-9.]+)%\s+<C>=([0-9.]+)\s+Cmax=([0-9.]+)'
    r'.*?beta=([0-9.]+)\(rd\)\s+'
    r'Q=(\d+)\s+g=([0-9.]+)GHz\s+C_c=([0-9.]+).*?ktot=([0-9.]+).*?tw_sig=\[([0-9., ]+)\]nm tw_z=(\d+)nm '
    r'tw_U0=(\d+)uK\s+L_fab=([0-9.]+).*?\s(\d+)s\s+lr=\S+(?:\s+\[R@V[0-9.]+=([0-9.]+)k/s\])?', re.M)
_KEYS = ('it', 'V', 'R', 'Tw', 'kept', 'Vceil', 'Vinf', 'eta', 'e2', 'C', 'Cmax', 'beta', 'Q', 'g', 'Cc', 'kappa',
         'sig', 'twz', 'U0', 'Lfab', 'wall_s', 'R_at_Vt')


def read_trajectory(log_text):
    """Per-iteration rows of an optimizer log: R (1e3/s), T_w* (ns), kept, V_ceil, V_inf, <eta>, <e2> (%), <C>,
    C_max, beta, Q, g (GHz), C_c, kappa (GHz), tweezer widths (nm), trap height (nm), depth (uK), L_fab and the
    wall time of the iteration (s); for a run with ``--R_floor`` also V (the visibility at the floor rate R) and
    R_at_Vt (the rate at V_target, 1e3/s)."""
    rows = []
    for m in _ROW.finditer(log_text):
        row = {k: v for k, v in zip(_KEYS, m.groups()) if v is not None}
        for k in row:
            if k == 'sig':
                row[k] = [float(s) for s in row[k].split(',')]
            elif k in ('it', 'Q', 'twz', 'U0', 'wall_s'):
                row[k] = int(row[k])
            else:
                row[k] = float(row[k])
        rows.append(row)
    return rows


def log_x_shift(log_text):
    """The device translation x_shift (um) reported by the optimizer for a short device (0 if absent)."""
    m = re.search(r'x_shift=([-+0-9.]+)', log_text)
    return float(m.group(1)) if m else 0.0


def log_ringdown(log_text, tag):
    """Resonance (THz) and loaded Q of the last ring-down with this tag (e.g. 'it1')."""
    m = re.findall(r'\[ringdown/fdtdx\] ' + re.escape(tag) + r':.*?f_res=([0-9.]+) Q=([0-9.]+)', log_text)
    return (float(m[-1][0]), float(m[-1][1])) if m else (float('nan'), float('nan'))


# ── layout of a design ───────────────────────────────────────────────────────────────────────────────────────────
def _geometry(keep, x_shift_um):
    from .geometry import CavityGeometry
    return CavityGeometry('cpu', torch.float64, keep=keep, x_shift_um=x_shift_um)


def design_layout(theta, keep, x_shift_um, atom_cx_um, xg=None):
    """Hole centres (um), axes (nm) and the beam half-width (nm) on xg, with x measured from the trap."""
    geo = _geometry(keep, x_shift_um)
    th = {k: v.double() for k, v in theta.items()}
    xg = torch.linspace(-16.0, 16.0, 6401, dtype=torch.float64) if xg is None else xg
    with torch.no_grad():
        lay = geo.layout(th, xg)
    cx = float(atom_cx_um)
    return dict(atom_cx=cx, cells=list(geo.keep), pos=(lay['positions'].numpy() - cx).tolist(),
                sx=(lay['sx'].numpy() * 1e3).tolist(), sy=(lay['sy'].numpy() * 1e3).tolist(),
                x=(xg.numpy() - cx).tolist(), w_half_nm=(lay['w_half_x'].numpy() * 1e3).tolist())


def fab_audit(theta, keep, x_shift_um):
    """Smallest features of a design (nm, except the beam-edge radius of curvature edge_R, um).

    The rail (SiN between a hole and the beam edge) is scanned across each hole on the full edge profile (per-cell
    and fine knots); hole_tip_R is b^2/a for semi-axes a >= b.
    """
    geo = _geometry(keep, x_shift_um)
    th = {k: v.double() for k, v in theta.items()}
    with torch.no_grad():
        ph = geo.to_physical(th)
        pos = geo.positions(ph['a'])

        def prof(xg):
            return geo.width_profile(ph['w'], pos, xg, ph.get('wf')).numpy()

        sx, sy, p = ph['sx'].numpy(), ph['sy'].numpy(), pos.numpy()
        rails = []
        for i in range(len(sx)):
            u = np.linspace(-0.5, 0.5, 201)
            half_y = 0.5 * sy[i] * np.sqrt(np.clip(1 - (2 * u) ** 2, 0, 1))
            rails.append(float((prof(torch.as_tensor(p[i] + u * sx[i])) - half_y).min()))
        xg = torch.linspace(float(p.min()) - 1, float(p.max()) + 1, 40001, dtype=torch.float64)
        w = prof(xg)
    x = xg.numpy(); d1 = np.gradient(w, x); d2 = np.gradient(d1, x)
    kap = np.abs(d2) / (1 + d1 ** 2) ** 1.5
    gaps = (p[1:] - p[:-1]) - 0.5 * (sx[1:] + sx[:-1])
    a_, b_ = np.maximum(sx, sy) / 2, np.minimum(sx, sy) / 2
    return dict(min_sx=1e3 * sx.min(), min_sy=1e3 * sy.min(), min_gap=1e3 * gaps.min(), rail=1e3 * min(rails),
                min_width=2e3 * w.min(), edge_R_um=1.0 / max(kap.max(), 1e-12), hole_tip_R=1e3 * (b_ ** 2 / a_).min())
