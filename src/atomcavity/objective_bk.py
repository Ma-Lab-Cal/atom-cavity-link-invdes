"""The Barrett-Kok objective: heralded-entanglement fidelity and rate over the Boltzmann cloud, differentiable.

In this repository it scores the designs and cuts for Supplement 1, Section S6 (paper/bk_check.py); none of the
paper's optimizations used it.

The protocol and the formulas are those of :mod:`atomcavity.barrett_kok` (bright atom: cycling atom + cavity; dark atom:
the six-level |F=1,mF=1> atom; two rounds with an ideal spin flip; herald = exactly one click in each round). For atoms
at cooperativities C_i (node A) and C_j (node B), positions frozen for the attempt:

    P_true,ij  = (1/2) p_i p_j (1 - (U_i + U_j)/2) - (1/4) p_i p_j (ell_i + ell_j)
    P_false,ij = (1/2)(p_i + p_j - p_i p_j)(ell_i + ell_j) + (1/2)[(1 - p_i) p_j ell_j + (1 - p_j) p_i ell_i]
    N_ij       = (1/4) p_i p_j (s_i + R_i)(s_j + R_j) + (1/4) s_i s_j O_ij^2 - (1/8) p_i p_j (ell_i + ell_j)

and over the cloud (bin weights w)

    F(T) = sum_ij w_i w_j N_ij / sum_ij w_i w_j (P_true,ij + P_false,ij),   R(T) = sum_ij w_i w_j P_ij / T_att.

Per node: p(T) (detected photons of the bright atom in the window [t_gate, t_gate + T]), ell(T) (detected photons of
the dark atom), s, R, U (dark atom: no jump; back in |d> after a jump; pumped to |F=2,mF=2>) and the clean amplitude
chi(t) (exactly one jump, detected at t, atom back in |u>), with O_ij(T) = int_window chi_i chi_j dt (chi is real for
resonant drive and cavity).

They come from a table (``data/bk_tp{t_p}_gate{gate}.npz``, made by ``python -m atomcavity.barrett_kok``), ln C in
[-6, 6.25] (step 0.125) x kappa/2pi in 3.67 GHz - 2.39 THz (30 points uniform in ln kappa), at beta = eta_fib = 1: p
and ell scale with beta eta_fib, chi with its root, s, R, U do not depend on it. p and ell are tabulated on 192 windows
10 ps - 30 ns (cubic in ln T; geometric in the first cell, a quadratic end node in the last, linear in T below 10 ps),
chi (the detected amplitude, flat in kappa at fixed C in the bad-cavity limit) on the pulse grid from the gate to the
end of the pulse (0.75 ps steps), with its value x0 and slope v0 at the end of the pulse. After the pulse chi is the
exact two-pole amplitude of the single-excitation atom + cavity, x0 and v0 fix it, and the poles follow from C and
kappa:

    chi(t_e + tau) = A_1 e^{u_1 tau} + A_2 e^{u_2 tau},  u_1,2 = -(gamma + kappa)/4 +- sqrt(((kappa - gamma)/4)^2 - g^2),
    A_1 = (v0 - u_2 x0) / (u_1 - u_2),  A_2 = (u_1 x0 - v0) / (u_1 - u_2),  g^2 = C kappa gamma / 4,

so O_ij(T) is the trapezoid sum over the pulse part (as barrett_kok.BarrettKok.overlaps) plus a closed form. The
table is interpolated with bicubic Hermite in (ln kappa, ln C) (fourth-order node slopes), all differentiable, away
from the edge cells; the cloud is binned as in :mod:`atomcavity.objective_v6`, 300 bins (75 bias F by +1e-4 and R by +0.2%).

Objectives. With ``R_floor``: the highest fidelity at a herald rate of at least R_floor, max F(T) over the windows with
R(T) >= R_floor. R grows with T, so these are the windows from T_r, the narrowest one, up to T_w_max: F at T_r (with T_r
differentiated implicitly) unless F is higher at a wider window, then F at the interior maximum, where dF/dT = 0 (or at
T_w_max); loss log(1 - F). Without it: the highest herald rate with F >= F_target, the widest such window (implicit
differentiation); loss -log(R / 1e3 per s). In aux, ``V_at_Tw`` (the driver's figure of merit) holds F.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .coincidence import _stencil
from .master_equation import GAMMA, gate_time
from .objective import em1
from .objective_v6 import ObjectiveV6, _wquant

DATA = Path(__file__).resolve().parent / 'data'
DEFAULTS = dict(F_target=0.98, T_att_us=5.0, t_p_ps=120.0, T_w_max_ns=30.0, eta_fib=0.99, K_C=300, lnC_lo=-5.875,
                lnC_hi=6.125, n_scan=192, n_bisect=60, n_golden=60, R_floor=None, gate='3sigma_field')
NODE_KEYS = ('chi', 'x0', 'v0', 'p', 'ell', 's', 'R', 'U', 'W')


def _node_slopes(Q, axis):
    """d/du of the table Q along a grid axis (0: ln kappa, 1: ln C) at the nodes, per cell: fourth-order central
    differences, second-order next to the ends, one-sided at them (the edge cells are never evaluated)."""
    Q = Q.movedim(axis, 0)
    D = torch.empty_like(Q)
    D[2:-2] = (Q[:-4] - 8 * Q[1:-3] + 8 * Q[3:-1] - Q[4:]) / 12
    D[1], D[-2] = 0.5 * (Q[2] - Q[0]), 0.5 * (Q[-1] - Q[-3])
    D[0], D[-1] = Q[1] - Q[0], Q[-1] - Q[-2]
    return D.movedim(0, axis)


def _hermite(u, n):
    """Cell index i and the cubic Hermite basis (value i, slope i, value i+1, slope i+1) at grid coordinate u (cells)."""
    u = u.clamp(0.0, n - 1.0)
    i = torch.clamp(torch.floor(u.detach()).long(), 0, n - 2)
    t = u - i.to(u.dtype)
    return i, torch.stack([(1 + 2 * t) * (1 - t) ** 2, t * (1 - t) ** 2, t * t * (3 - 2 * t), t * t * (t - 1)], -1)


class BKTable:
    """The tabulated single-node quantities for one pulse length and gate."""

    def __init__(self, t_p_ps=120.0, gate='3sigma_field', device='cpu', path=None):
        path = Path(path) if path else DATA / f'bk_tp{t_p_ps:.0f}_gate{gate}.npz'
        if not path.exists():
            raise FileNotFoundError(f'no Barrett-Kok table {path}: make it with python -m atomcavity.barrett_kok '
                                    f'--tp_ps {t_p_ps:g} --gate {gate} (tables are never interpolated in the pulse)')
        z = np.load(path)
        if abs(float(z['tp']) * 1e12 - t_p_ps) > 1e-6 or str(z['gate']) != gate:
            raise ValueError(f'{path} is for t_p = {float(z["tp"]) * 1e12} ps, gate {z["gate"]}')
        if abs(float(z['gamma']) / GAMMA - 1.0) > 1e-12:
            raise ValueError(f'{path} was made with gamma = {float(z["gamma"])}, not {GAMMA}')
        if 'chi_norm' not in z.files or str(z['chi_norm']) != 'detected':
            raise ValueError(f'{path} stores chi / sqrt(kappa) (an old table): remake it')
        f = lambda k: torch.tensor(z[k], dtype=torch.float64, device=device)
        self.lnC, self.lnk, self.T = f('lnC'), f('lnkappa'), f('T')
        self.lnT = torch.log(self.T)
        for name, ax in (('ln C', z['lnC']), ('ln kappa', z['lnkappa']), ('ln T', np.log(z['T']))):
            if not np.allclose(np.diff(ax), ax[1] - ax[0], rtol=1e-9, atol=0):
                raise ValueError(f'{path}: the {name} grid must be uniform')
        self.dlnC, self.dlnk, self.dlnT = (float(a[1] - a[0]) for a in (self.lnC, self.lnk, self.lnT))
        self.t_gate, self.h, self.te = float(z['t_gate']), float(z['h']), float(z['te'])
        self.Q = {k: f(k) for k in NODE_KEYS}                         # (n_kappa, n_C, ...)
        # node slopes for the bicubic Hermite interpolation: d/d ln kappa, d/d ln C and the cross slope
        self.S = {}
        for k, Q in self.Q.items():
            DC = _node_slopes(Q, 1)
            self.S[k] = (_node_slopes(Q, 0), DC, _node_slopes(DC, 0))
        self.L_pulse = (self.Q['chi'].shape[-1] - 1) * self.h         # te - t_gate: the pulse part of the window
        if abs(self.t_gate + self.L_pulse - self.te) > 1e-6 * self.h:
            raise ValueError(f'{path}: the chi samples do not span the gate to the end of the pulse')

    def nodes(self, Cb, kappa):
        """Every single-node quantity at the bins' cooperativities Cb (K,) and the cavity decay rate kappa (rad/s):
        bicubic Hermite in (ln kappa, ln C) with fourth-order node slopes (Catmull-Rom's second-order slopes leave
        1e-3 errors in d ln p / d ln C and d ln O / d ln C, and F depends on their difference); differentiable in both.
        dict of (K, ...) tensors."""
        lk = torch.log(torch.as_tensor(kappa, dtype=torch.float64, device=Cb.device))
        if not (float(self.lnk[1]) - 1e-9 <= float(lk) <= float(self.lnk[-2]) + 1e-9):      # (edge cells: one-sided)
            raise ValueError(f'kappa/2pi = {math.exp(float(lk)) / 2 / math.pi / 1e9:.3f} GHz outside the Barrett-Kok '
                             f'table ({math.exp(float(self.lnk[1])) / 2 / math.pi / 1e9:.3f}..'
                             f'{math.exp(float(self.lnk[-2])) / 2 / math.pi / 1e9:.3f} GHz)')
        c = Cb.detach()
        lo, hi = math.exp(float(self.lnC[1])), math.exp(float(self.lnC[-2]))
        if float(c.min()) < lo * 0.999 or float(c.max()) > hi * 1.001:
            raise ValueError(f'cooperativity {float(c.min()):.3g}..{float(c.max()):.3g} outside the table '
                             f'({lo:.3g}..{hi:.3g})')
        ik, a = _hermite(((lk - self.lnk[0]) / self.dlnk).reshape(1), len(self.lnk))
        jC, hC = _hermite((torch.log(Cb) - self.lnC[0]) / self.dlnC, len(self.lnC))        # (K,), (K, 4)
        i, a = int(ik[0]), a[0]
        out = {}
        for name, Q in self.Q.items():
            DK, DC, DKC = self.S[name]
            Qk = a[0] * Q[i] + a[1] * DK[i] + a[2] * Q[i + 1] + a[3] * DK[i + 1]           # (n_C, ...) at kappa
            Dk = a[0] * DC[i] + a[1] * DKC[i] + a[2] * DC[i + 1] + a[3] * DKC[i + 1]       # its d/d ln C slopes
            b = [hC[:, m].reshape((-1,) + (1,) * (Qk.dim() - 1)) for m in range(4)]
            out[name] = b[0] * Qk[jC] + b[1] * Dk[jC] + b[2] * Qk[jC + 1] + b[3] * Dk[jC + 1]
        return out

    def at_T(self, curves, T):
        """Cubic in ln T of window curves (K, n_T) at a scalar window T (tensor); geometric in the first cell (the cubic
        stencil there repeats T[0], 1e-3 off for counts that grow like T); in the last cell the stencil's fourth node is
        the quadratic extrapolation of the last three (clamped, it is 1e-3 off); linear in T below the grid."""
        if float(T) > float(self.T[-1]) * (1 + 1e-3):         # (the window search's slope step may reach 1e-4 past)
            raise ValueError(f'window {float(T):.3e} s beyond the table ({float(self.T[-1]):.3e} s)')
        if float(T) <= float(self.T[0]):
            return curves[:, 0] * (T / self.T[0])
        if float(T) < float(self.T[1]):
            a, b = curves[:, 0].clamp(min=1e-300), curves[:, 1].clamp(min=1e-300)
            return a * (b / a) ** ((torch.log(T) - self.lnT[0]) / self.dlnT)
        n = len(self.lnT)
        idx, w = _stencil(((torch.log(T) - self.lnT[0]) / self.dlnT).reshape(1), n)
        if int(idx[0, 1]) == n - 2:
            c = curves[:, n - 3:]
            return (c * w[0, :3]).sum(-1) + (3.0 * c[:, 2] - 3.0 * c[:, 1] + c[:, 0]) * w[0, 3]
        return (curves[:, idx[0]] * w[0]).sum(-1)


class ObjectiveBK:
    """Barrett-Kok fidelity at a fixed herald rate (or the herald rate at a fixed fidelity) over the cloud.

    Args:
        params (dict): Overrides of ``DEFAULTS``.
        device: Torch device for the float64 arithmetic.
    """

    bins = ObjectiveV6.bins                    # cloud samples -> ln C bins, exactly as the HOM objective

    def __init__(self, params=None, device='cpu'):
        self.P = dict(DEFAULTS, **(params or {}))
        self.dev = device
        tp = float(self.P['t_p_ps'])
        self.table = BKTable(tp, self.P['gate'], device=device)
        if abs(gate_time(self.P['gate'], tp * 1e-12) - self.table.t_gate) > 1e-18:
            raise ValueError('the gate of the table differs from the gate rule')
        self.T_att = self.P['T_att_us'] * 1e-6
        self.T_max = self.P['T_w_max_ns'] * 1e-9
        if self.T_max > float(self.table.T[-1]) * (1 + 1e-9):
            raise ValueError(f'T_w_max beyond the table ({float(self.table.T[-1]) * 1e9:.1f} ns)')
        lnC = self.table.lnC
        if not (float(lnC[1]) - 1e-9 <= float(self.P['lnC_lo']) and float(self.P['lnC_hi']) <= float(lnC[-2]) + 1e-9):
            raise ValueError(f'the ln C bins [{self.P["lnC_lo"]}, {self.P["lnC_hi"]}] reach the edge cells of the table '
                             f'({float(lnC[0])}..{float(lnC[-1])})')

    # ── per-node quantities and the clean-amplitude overlaps ─────────────────────────────────────────────────────
    def prepare(self, C_box, coords, beta, kappa, pos, w):
        C_box = C_box.double()
        beta = torch.as_tensor(beta, dtype=torch.float64, device=self.dev)
        kappa = torch.as_tensor(kappa, dtype=torch.float64, device=self.dev)
        coords = [torch.as_tensor(c, dtype=torch.float64, device=self.dev) for c in coords]
        pos = torch.as_tensor(pos, dtype=torch.float64, device=self.dev)
        w = torch.as_tensor(w, dtype=torch.float64, device=self.dev)
        if not 0.0 < float(beta) <= 1.0 + 1e-9:
            raise ValueError(f'beta {float(beta):.4f} outside (0, 1]')
        Cb, wb, C_n = self.bins(C_box, coords, pos, w)
        n = self.table.nodes(Cb, kappa)
        # the two poles of the single-excitation amplitude after the pulse and its two-pole coefficients; within 1e-4 b
        # of critical damping the poles are split by 1e-4 b (the amplitude is even in the splitting: 1e-8 relative; a
        # smaller split loses the overlap to cancellation)
        b = 0.5 * (GAMMA + kappa)
        disc2 = b * b - 4.0 * (0.25 * GAMMA * kappa + Cb * kappa * GAMMA / 4.0)
        disc = torch.sqrt(torch.complex(disc2, torch.zeros_like(disc2)))
        floor = (1e-4 * b).to(disc.dtype)
        disc = torch.where(disc.abs() < 1e-4 * b, floor, disc)
        u = torch.stack([0.5 * (-b + disc), 0.5 * (-b - disc)], -1)                     # (K, 2), u_1 - u_2 = disc
        x0, v0 = n['x0'].to(disc.dtype), n['v0'].to(disc.dtype)
        A = torch.stack([(v0 - u[:, 1] * x0) / disc, (u[:, 0] * x0 - v0) / disc], -1)  # (K, 2)
        X, h = n['chi'], self.table.h
        wts = torch.full((X.shape[1],), h, dtype=torch.float64, device=self.dev)
        wts[0] = wts[-1] = 0.5 * h
        return dict(Cb=Cb, wb=wb, C_n=C_n, w=w, n=n, X=X, be=beta * self.P['eta_fib'],
                    G_full=(X * wts) @ X.T,                                              # whole pulse part
                    lam=u[:, None, :, None] + u.conj()[None, :, None, :],               # (K, K, 2, 2)
                    AA=A[:, None, :, None] * A.conj()[None, :, None, :], W2=wb[:, None] * wb[None, :])

    def overlap(self, k, T):
        """int_{t_gate}^{t_gate + T} chi_i chi_j dt at beta = eta_fib = 1 (K, K): trapezoid on the pulse grid (a
        linear chi in the last, partial cell), the closed form after the pulse."""
        h, X, L = self.table.h, k['X'], self.table.L_pulse
        if float(T) <= L:
            m = min(int(math.floor(float(T) / h)), X.shape[1] - 2)
            frac = T / h - m
            O = torch.zeros(X.shape[0], X.shape[0], dtype=torch.float64, device=X.device)
            if m > 0:
                wts = torch.full((m + 1,), h, dtype=torch.float64, device=X.device)
                wts[0] = wts[-1] = 0.5 * h
                O = O + (X[:, :m + 1] * wts) @ X[:, :m + 1].T
            x0, x1 = X[:, m], X[:, m + 1]
            xf = x0 + frac * (x1 - x0)
            return O + 0.5 * frac * h * (x0[:, None] * x0[None, :] + xf[:, None] * xf[None, :])
        tau = T - L
        return k['G_full'] + (k['AA'] * tau * em1(k['lam'] * tau)).sum((-2, -1)).real

    def at(self, k, T, parts=False):
        """(heralds per attempt, their overlap with the target state) summed over the cloud at window T (tensor)."""
        tab, n = self.table, k['n']
        p = k['be'] * tab.at_T(n['p'], T)
        ell = k['be'] * tab.at_T(n['ell'], T)
        O = k['be'] * self.overlap(k, T)
        s, R, U = n['s'], n['R'], n['U']
        pp = p[:, None] * p[None, :]
        ls = ell[:, None] + ell[None, :]
        pl = p * ell
        P_true = 0.5 * pp * (1.0 - 0.5 * (U[:, None] + U[None, :])) - 0.25 * pp * ls
        P_false = 0.5 * (p[:, None] + p[None, :] - pp) * ls + 0.5 * ((1 - p)[:, None] * pl[None, :]
                                                                      + pl[:, None] * (1 - p)[None, :])
        sr = s + R
        coh = 0.25 * (s[:, None] * s[None, :]) * O ** 2
        N = 0.25 * pp * (sr[:, None] * sr[None, :]) + coh - 0.125 * pp * ls
        W2 = k['W2']
        Pt, Pf, Nm = (W2 * P_true).sum(), (W2 * P_false).sum(), (W2 * N).sum()
        if not parts:
            return Pt + Pf, Nm
        wb = k['wb']
        return Pt + Pf, Nm, dict(false_frac=float(Pf / (Pt + Pf)), coh=float((W2 * coh).sum() / (0.25 * (W2 * pp).sum())),
                                 p_mean=float(wb @ p), ell_mean=float(wb @ ell), s_mean=float(wb @ s),
                                 U_mean=float(wb @ U), W_mean=float(wb @ n['W']))

    # ── objectives ───────────────────────────────────────────────────────────────────────────────────────────────
    def __call__(self, C_box, coords, beta, kappa, pos, w):
        """(loss, R_per_s, aux); the loss conventions of :class:`atomcavity.objective_v6.ObjectiveV6`."""
        P = self.P
        k = self.prepare(C_box, coords, beta, kappa, pos, w)
        Cb, wb, C_n = k['Cb'], k['wb'], k['C_n']
        dev = self.dev
        tt = lambda x: torch.tensor(float(x), dtype=torch.float64, device=dev)

        def F_of(T):
            Ph, Nm = self.at(k, T)
            return Nm / Ph.clamp(min=1e-300), Ph

        with torch.no_grad():
            Tg = np.geomspace(float(self.table.T[1]), self.T_max, int(P['n_scan']))    # windows from 10.4 ps
            scan = [F_of(tt(T)) for T in Tg]
            Fs = np.array([float(f) for f, _ in scan]); Rs = np.array([float(r) for _, r in scan]) / self.T_att
            aux = dict(F_max=float(Fs.max()), V_ceiling=float(Fs.max()), V_inf=float(Fs[-1]), R_inf=float(Rs[-1]),
                       w_C_below=self._clamped[0], w_C_above=self._clamped[1],
                       eta_mean=float(wb @ (k['be'] * self.table.at_T(k['n']['p'], tt(self.T_max)))),
                       C_mean=float((wb * Cb).sum()), C_max=float(Cb.max()), n_cells=int(wb.numel()),
                       C_ratio_p95_p05=float(_wquant(C_n, k['w'], 0.95) / _wquant(C_n, k['w'], 0.05)))
        if P.get('R_floor') is not None:
            return self._fidelity_at_rate(k, F_of, Tg, Fs, Rs, aux)
        Ft = float(P['F_target'])
        ok = np.nonzero(Fs >= Ft)[0]
        if len(ok) == 0:
            # no window reaches F_target: push the best fidelity up
            Fm = F_of(tt(Tg[int(np.argmax(Fs))]))[0]
            loss = 20.0 + 100.0 * (Ft - Fm)
            return loss, torch.zeros((), dtype=torch.float64, device=dev), dict(aux, feasible=False, T_w_ns=0.0,
                                                                                  kept=0.0, R_per_s=0.0)
        i = int(ok[-1])
        if i == len(Tg) - 1:
            Tw = tt(self.T_max)
        else:
            with torch.no_grad():                       # bisect the LAST bracket (no monotonicity assumed)
                lo, hi = float(Tg[i]), float(Tg[i + 1])
                for _ in range(int(P['n_bisect'])):
                    mid = math.sqrt(lo * hi)
                    if float(F_of(tt(mid))[0]) >= Ft:
                        lo = mid
                    else:
                        hi = mid
                Td = 0.5 * (lo + hi)
                hh = 1e-4 * Td
                sl = (float(F_of(tt(Td + hh))[0]) - float(F_of(tt(Td - hh))[0])) / (2 * hh)
            Tdt = tt(Td)
            Tw = Tdt - (F_of(Tdt)[0] - Ft) / (sl if abs(sl) > 1e-30 else -1e-30)
        Ph, Nm, parts = self.at(k, Tw, parts=True)
        R = Ph / self.T_att
        loss = -torch.log(R * 1e-3 + 1e-30)
        with torch.no_grad():
            aux.update(parts, feasible=True, T_w_ns=float(Tw) * 1e9, kept=float(R) / float(Rs[-1]),
                       R_per_s=float(R), V_at_Tw=float(Nm / Ph), F_at_Tw=float(Nm / Ph), window='widest')
        return loss, R, aux

    def _fidelity_at_rate(self, k, F_of, Tg, Fs, Rs, aux):
        """loss log(1 - F) at the best window with R >= R_floor (see the module notes)."""
        P = self.P; Rf = float(P['R_floor']); dev = self.dev
        tt = lambda x: torch.tensor(float(x), dtype=torch.float64, device=dev)
        rate = lambda T: F_of(T)[1] / self.T_att
        if float(Rs[-1]) < Rf:
            loss = 20.0 + 10.0 * torch.log(Rf / rate(tt(self.T_max)))
            return loss, torch.zeros((), dtype=torch.float64, device=dev), dict(
                aux, feasible=False, R_floor=Rf, T_w_ns=self.T_max * 1e9, kept=1.0, R_per_s=float(Rs[-1]),
                V_at_Tw=0.0, F_at_Tw=0.0)
        with torch.no_grad():                           # R grows with the window: bisect the first bracket above
            i = int(np.nonzero(Rs >= Rf)[0][0])
            lo = float(Tg[i - 1]) if i > 0 else 0.0
            hi = float(Tg[i])
            for _ in range(int(P['n_bisect'])):
                mid = math.sqrt(lo * hi) if lo > 0 else 0.5 * hi
                if float(rate(tt(mid))) >= Rf:
                    hi = mid
                else:
                    lo = mid
            Td = 0.5 * (lo + hi)
            hh = 1e-4 * Td
            sl = (float(rate(tt(Td + hh))) - float(rate(tt(Td - hh)))) / (2 * hh)
            F_r = float(F_of(tt(Td))[0])
            # the best fidelity at the wider windows: refine the scan maximum beyond T_r (golden section in ln T)
            beyond = np.nonzero(Tg > Td)[0]
            window, T_star = 'narrowest', None
            if beyond.size and float(Fs[beyond].max()) > F_r:
                j = int(beyond[np.argmax(Fs[beyond])])
                if j == len(Tg) - 1:
                    window, T_star = 'cap', self.T_max
                else:
                    a, c = math.log(max(Td, float(Tg[max(j - 1, 0)]))), math.log(float(Tg[j + 1]))
                    gr = 0.5 * (math.sqrt(5.0) - 1.0)
                    x1, x2 = c - gr * (c - a), a + gr * (c - a)
                    f1, f2 = float(F_of(tt(math.exp(x1)))[0]), float(F_of(tt(math.exp(x2)))[0])
                    for _ in range(int(P['n_golden'])):
                        if f1 >= f2:
                            c, x2, f2 = x2, x1, f1
                            x1 = c - gr * (c - a); f1 = float(F_of(tt(math.exp(x1)))[0])
                        else:
                            a, x1, f1 = x1, x2, f2
                            x2 = a + gr * (c - a); f2 = float(F_of(tt(math.exp(x2)))[0])
                    xm = 0.5 * (a + c)
                    if float(F_of(tt(math.exp(xm)))[0]) > F_r:
                        window, T_star = 'interior', math.exp(xm)
        if T_star is None:                              # the narrowest window: implicit differentiation
            Tdt = tt(Td)
            Tw = Tdt - (rate(Tdt) - Rf) / (sl if abs(sl) > 1e-30 else 1e-30)
        else:                                           # an interior maximum (dF/dT = 0) or the cap: T fixed
            Tw = tt(T_star)
        Ph, Nm, parts = self.at(k, Tw, parts=True)
        F = Nm / Ph
        loss = torch.log((1.0 - F).clamp(min=1e-12))
        R = Ph / self.T_att
        with torch.no_grad():
            aux.update(parts, feasible=True, R_floor=Rf, T_w_ns=float(Tw) * 1e9, T_r_ns=Td * 1e9,
                       kept=float(R) / float(Rs[-1]), R_per_s=float(R), V_at_Tw=float(F), F_at_Tw=float(F),
                       F_at_T_r=F_r, window=window, V_rises_beyond=False)
        return loss, R, aux
