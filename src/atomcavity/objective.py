"""The rate objective: heralded photon-pair rate at a fixed Hong-Ou-Mandel visibility.

    R = R_pair(T_w*),     T_w* = the widest coincidence window with Vbar(T_w) >= V_target      [pairs / s]

Both nodes are driven by a pi pulse every T_att; each sends its photon to one input of a 50:50 fibre coupler with a
detector on each output. R_pair is the coincidence rate and Vbar the HOM visibility of those coincidences.

Each atom position i in the thermal cloud has cooperativity C_i and an exact two-pole photon amplitude
f_i(t) = sum_p U_ip exp(u_ip t), u_ip = -(kappa + gamma)/4 +- sqrt(((kappa - gamma)/4)^2 - g_i^2). A finite pulse
(width t_p) lets a node emit twice with probability e2_i = p2(Gamma_i t_p); those photons share an input port, give a
coincidence with probability 1/2 and herald nothing. The pulse also leaks to the other hyperfine ground state (hl),
whose photon does not interfere. All window integrals are closed form:

    I_uv(T) = int_{|tau|<=T} [ int u(t) v*(t-tau) dt ] dtau
            = sum_pq K_pq T [ em1(u_p T) + em1(v*_q T) ],   K_pq = -U_p V*_q / (u_p + v*_q),   em1(z) = (e^z - 1)/z
    N_ref(T) = sum_ij W_ij q_i q_j (1/2) I_{Pi,Pj}(T)  +  2 sum_i w_i e2_i eta_i^2 (1/2) I_{Pi,Pi}(T)
    N_num(T) = (1 - hl)^2 sum_ij W_ij q_i q_j (1/2) Re I_{hij,hij}(T)
    Vbar = N_num / N_ref,   R_pair = 2 N_ref / T_att,   P_i = |f_i|^2,   h_ij = f_i f_j*,   q_i = 1 - e2_i

T_w* is found by a scan and bisection every call; the gradient passes through it by implicit differentiation,
dT*/dtheta = -(dVbar/dtheta)/(dVbar/dT), implemented as a one-step Newton re-attach with a detached slope. Vbar is
phase-blind, so the cloud is binned in log C only (fixed edges, linear assignment to the two straddling bins, so the
loss is continuous in the design).

The flipped objective (``R_floor`` set, pairs/s): the visibility at a fixed rate,

    Vbar(T_r*),     T_r* = the narrowest coincidence window with R_pair(T_r) >= R_floor,     loss = log(1 - Vbar)

R_pair grows monotonically with the window, so T_r* is a plain bisection; the gradient passes through it the same way,
dT*/dtheta = -(dR/dtheta)/(dR/dT). A design whose full 30-ns window falls short of R_floor gets
20 + 10 log(R_floor / R_pair(T_max)) instead (pushes that rate up).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .constants import GAMMA_RB, HBAR
from .pulse_data import PULSE

GAMMA = float(GAMMA_RB)                     # D2 natural linewidth, rad/s
KB, M_RB = 1.380649e-23, 1.44316060e-25     # J/K, kg
XI_PIPELINE = 0.5                           # the C box's reference xi (C is rescaled by xi / XI_PIPELINE)

DEFAULTS = dict(
    T_uK=50.0, V_target=0.95, T_att_us=5.0, t_p_ps=80.0, T_w_max_ns=30.0,
    f_x_kHz=216.175853, f_y_kHz=289.652748, f_z_kHz=866.133317, z0_nm=204.0, z_min_nm=100.0,
    eta_fib=0.99,
    two_pole=True,        # exact two-pole amplitude (the only form implemented)
    doubles=True,         # multi-excitation and hyperfine-leak errors of the finite pulse
    # The C box covers z >= 0 only; fold_z folds sample z to |z| like y (atom at the slab mid-plane).
    fold_z=False,
    n_sobol_log2=15,
    K_C=48,               # unused by the fixed binning
    n_scan=192, n_bisect=60, xi=0.5,
    # Cloud binning in log C: fixed edges [lnC_lo, lnC_hi] with K_C_fixed bins (the only mode implemented).
    bin_mode='fixed', lnC_lo=-7.0, lnC_hi=7.0, K_C_fixed=96,
    # Attempt cycle. False: every attempt takes T_att, R = 2 N_ref / T_att. True: an attempt cannot end before both
    # photons are out, so each atom pair (i, j) cycles in T_att + max(tau_i, tau_j), tau = 1/(Gamma (1 + C)):
    #     R = 2 [ sum_ij (1/2) W_ij I_{Pi,Pj}(T_w*) / (T_att + max(tau_i, tau_j))
    #             + sum_i wf_i I_{Pi,Pi}(T_w*) / (T_att + tau_i) ]
    # Vbar, T_w* and `kept` are unchanged (Vbar is a ratio of window integrals).
    emit_cycle=False,
    # Fixed cloud instead of the thermal-harmonic one: (sx, sy, sz) in nm, and an optional hard per-axis cutoff
    # |offset| <= trunc_nm.
    sigma_nm_fixed=None, trunc_nm=None,
    # Flipped objective: maximise the visibility at this pair rate (pairs/s) instead of the rate at V_target.
    R_floor=None,
)


def sigma_nm(T_uK, f_kHz):
    """rms width (nm) of a thermal 87Rb cloud in a harmonic trap of frequency f_kHz, including zero-point motion."""
    w = 2 * math.pi * f_kHz * 1e3
    return math.sqrt(HBAR / (2 * M_RB * w) / math.tanh(HBAR * w / (2 * KB * T_uK * 1e-6))) * 1e9


def sobol_offsets_um(P, seed=5):
    """Scrambled-Sobol Gaussian cloud samples (um) around the trap centre, cut below z_min; and the widths used."""
    from scipy.stats import norm, qmc
    if P.get('sigma_nm_fixed') is not None:
        s = [float(v) * 1e-3 for v in P['sigma_nm_fixed']]
    else:
        s = [sigma_nm(P['T_uK'], P[f'f_{a}_kHz']) * 1e-3 for a in ('x', 'y', 'z')]
    g = norm.ppf(np.clip(qmc.Sobol(3, scramble=True, seed=seed).random_base2(int(P['n_sobol_log2'])),
                         1e-12, 1 - 1e-12))
    off = np.c_[g[:, 0] * s[0], g[:, 1] * s[1], g[:, 2] * s[2]]
    keep = (P['z0_nm'] * 1e-3 + off[:, 2]) >= P['z_min_nm'] * 1e-3
    if P.get('trunc_nm') is not None:
        keep &= (np.abs(off) <= float(P['trunc_nm']) * 1e-3).all(axis=1)
    return off[keep], s


def trilinear_setup(coords, pts):
    """Per-axis lower indices and fractions of ``pts`` (N, 3) on the grid ``coords`` (clamped to the grid)."""
    idx, wts = [], []
    for a in range(3):
        c = coords[a]; p = pts[:, a].clamp(c[0], c[-1])
        i0 = torch.clamp(torch.searchsorted(c, p) - 1, 0, len(c) - 2)
        t = ((p - c[i0]) / (c[i0 + 1] - c[i0])).clamp(0, 1)
        idx.append(i0); wts.append(t)
    return idx, wts


def trilinear(V, idx, wts):
    (ix, iy, iz), (tx, ty, tz) = idx, wts
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (tx if dx else 1 - tx) * (ty if dy else 1 - ty) * (tz if dz else 1 - tz)
                out = out + w * V[ix + dx, iy + dy, iz + dz]
    return out


def em1(z):
    """(e^z - 1)/z for complex z, stable as |z| -> 0 (used at T -> 0 for the visibility ceiling)."""
    small = z.abs() < 1e-6
    zs = torch.where(small, torch.ones_like(z), z)
    return torch.where(small, 1.0 + z / 2.0 + z * z / 6.0, (torch.exp(zs) - 1.0) / zs)


class P2Table:
    """p2(x) = P(>= 2 photons | Gaussian pi pulse), x = Gamma t_p; log-log interpolation, differentiable."""

    def __init__(self, device='cpu'):
        d = PULSE
        k2 = sorted(d['p2'], key=float)
        self.lx = torch.tensor(np.log([float(k) for k in k2]), dtype=torch.float64, device=device)
        self.ly = torch.tensor(np.log([d['p2'][k]['P2'] for k in k2]), dtype=torch.float64, device=device)
        self.slope = float((self.ly[-1] - self.ly[-2]) / (self.lx[-1] - self.lx[-2]))
        kl = sorted(d['leak'], key=float)
        self._Lt = np.array([float(k) for k in kl])
        self._Ly = np.array([max(d['leak'][k]['numeric'], 1e-30) for k in kl])

    def hf_leak(self, tp_ps):
        """Hyperfine-leak probability of a pi pulse of width tp_ps (log-interpolated, clamped to the table)."""
        if tp_ps <= self._Lt[0]: return float(self._Ly[0])
        if tp_ps > self._Lt[-1]: return float(self._Ly[-1])
        return float(np.exp(np.interp(tp_ps, self._Lt, np.log(self._Ly))))

    def __call__(self, x):
        lxq = torch.log(x.clamp(min=1e-30))
        i = torch.clamp(torch.searchsorted(self.lx, lxq) - 1, 0, len(self.lx) - 2)
        t = (lxq - self.lx[i]) / (self.lx[i + 1] - self.lx[i])
        inside = torch.exp(self.ly[i] + t * (self.ly[i + 1] - self.ly[i]))
        lo = torch.exp(self.ly[0] - self.lx[0]) * x                        # linear below the table
        hi = torch.exp(self.ly[-1]) * (x / torch.exp(self.lx[-1])) ** self.slope
        return torch.where(lxq < self.lx[0], lo, torch.where(lxq > self.lx[-1], hi, inside))


class ObjectiveV5:
    """Pair rate at fixed visibility. Caches the Sobol cloud and the pulse tables.

    Args:
        params (dict): Overrides of ``DEFAULTS``.
        device: Torch device for the internal float64 arithmetic.
    """

    def __init__(self, params=None, device='cpu'):
        self.P = dict(DEFAULTS, **(params or {}))
        if not self.P['two_pole'] or str(self.P['bin_mode']) != 'fixed':
            raise ValueError("only two_pole=True and bin_mode='fixed' are implemented")
        self.dev = device
        off, self.sigma_nm_xyz = sobol_offsets_um(self.P)
        self.S = torch.tensor(off, dtype=torch.float64, device=device)
        # Unit draws, so a differentiable cloud width can be supplied per call: the Sobol set is fixed and only its
        # scale moves, which keeps the sampling noise identical across designs. The z_min cut stays at the nominal
        # widths (it sits ~4 sigma below the trap and removes essentially nothing).
        self.sigma0_um = torch.tensor(self.sigma_nm_xyz, dtype=torch.float64, device=device)
        self.S_unit = self.S / self.sigma0_um[None, :]
        self.p2 = P2Table(device)
        self.hl = self.p2.hf_leak(self.P['t_p_ps']) if self.P['doubles'] and self.P['t_p_ps'] > 0 else 0.0
        self.T_att = self.P['T_att_us'] * 1e-6
        self.T_max = self.P['T_w_max_ns'] * 1e-9

    # ── the photon amplitude and the four closed-form kernels ─────────────────────────────────────────────────────
    def _kernels(self, Cb, wb, beta, kappa):
        P = self.P
        eta = beta * Cb / (1.0 + Cb) * P['eta_fib']
        g = torch.sqrt((Cb * kappa * GAMMA / 4.0).clamp(min=1e-30))
        b = 0.5 * (GAMMA + kappa)
        disc2 = b * b - 4.0 * (0.25 * GAMMA * kappa + g * g)
        disc = torch.sqrt(torch.complex(disc2, torch.zeros_like(disc2)))
        u = torch.stack([0.5 * (-b + disc), 0.5 * (-b - disc)], -1)            # (K, 2)
        sig = torch.tensor([1.0, -1.0], dtype=torch.float64, device=self.dev)
        Z = (-(sig[:, None] * sig[None, :]) / (u[:, :, None] + u.conj()[:, None, :])).real.sum((-2, -1))
        U = (sig[None, :] / torch.sqrt(Z.clamp(min=1e-300))[:, None]).to(u.dtype)
        # |f_i|^2 -> 4 terms; h_ij = f_i f_j* -> 4 terms
        a = (U[:, :, None] * U.conj()[:, None, :]).reshape(len(U), -1)              # (K, 4)
        al = (u[:, :, None] + u.conj()[:, None, :]).reshape(len(u), -1)             # (K, 4)
        hc = (U[:, None, :, None] * U.conj()[None, :, None, :]).reshape(len(U), len(U), -1)   # (K, K, 4)
        hr = (u[:, None, :, None] + u.conj()[None, :, None, :]).reshape(len(u), len(u), -1)
        # T-independent K_pq, contracted over the index that does not carry T
        Kpp = -(a[:, None, :, None] * a.conj()[None, :, None, :]) / (al[:, None, :, None] + al.conj()[None, :, None, :])
        Khh = -(hc[..., :, None] * hc.conj()[..., None, :]) / (hr[..., :, None] + hr.conj()[..., None, :])
        Kii = -(a[:, :, None] * a.conj()[:, None, :]) / (al[:, :, None] + al.conj()[:, None, :])
        if self.P['doubles'] and self.P['t_p_ps'] > 0:
            e2 = self.p2(GAMMA * (1.0 + Cb) * self.P['t_p_ps'] * 1e-12).clamp(0.0, 0.5)
        else:
            e2 = torch.zeros_like(Cb)
        q = 1.0 - e2
        W = (wb * eta)[:, None] * (wb * eta)[None, :] * (q[:, None] * q[None, :])
        wf = 2.0 * 0.5 * wb * e2 * eta ** 2
        tau = 1.0 / (GAMMA * (1.0 + Cb))                                   # emission time, s
        cyc = self.T_att + torch.maximum(tau[:, None], tau[None, :])       # (K, K) pair cycle
        return dict(eta=eta, e2=e2, al=al, hr=hr, W=W, wf=wf, tau=tau, cyc=cyc,
                    Kpp_m=Kpp.sum(-1), Kpp_n=Kpp.sum(-2), Khh_m=Khh.sum(-1), Khh_n=Khh.sum(-2),
                    Kii_m=Kii.sum(-1), Kii_n=Kii.sum(-2))

    def _counts(self, k, T, per_cycle=False):
        """N_ref(T), N_num(T) for a scalar tensor T; with ``per_cycle`` also the reference counts divided by each
        pair's own attempt cycle (a rate in 1/s, R = 2 x that; ``emit_cycle``)."""
        E = em1(k['al'] * T)                                              # (K, 4)
        Ipp = T * (torch.einsum('ijm,im->ij', k['Kpp_m'], E)
                   + torch.einsum('ijn,jn->ij', k['Kpp_n'], E.conj())).real
        Eh = em1(k['hr'] * T)                                             # (K, K, 4)
        Ihh = T * (torch.einsum('ijm,ijm->ij', k['Khh_m'], Eh)
                   + torch.einsum('ijn,ijn->ij', k['Khh_n'], Eh.conj())).real
        N_ref = 0.5 * (k['W'] * Ipp).sum()
        N_num = (1.0 - self.hl) ** 2 * 0.5 * (k['W'] * Ihh).sum()
        N_rate = 0.5 * (k['W'] * Ipp / k['cyc']).sum() if per_cycle else None
        if self.P['doubles'] and self.P['t_p_ps'] > 0:
            Iii = T * (torch.einsum('im,im->i', k['Kii_m'], E)
                       + torch.einsum('in,in->i', k['Kii_n'], E.conj())).real
            N_ref = N_ref + (k['wf'] * Iii).sum()
            if per_cycle:
                N_rate = N_rate + (k['wf'] * Iii / (self.T_att + k['tau'])).sum()
        return (N_ref, N_num, N_rate) if per_cycle else (N_ref, N_num)

    def __call__(self, C_box, coords, beta, kappa, sigma_um=None, center_shift_um=None):
        """Loss, rate and diagnostics of one design.

        Args:
            C_box (torch.Tensor): (bx, by, bz) sigma+ cooperativity on the atom box.
            coords (tuple): (X, Y >= 0, Z) box coordinates in um relative to the nominal trap centre.
            beta, kappa: waveguide fraction and total linewidth (rad/s).
            sigma_um: optional (3,) differentiable cloud widths in um (e.g. from the simulated tweezer); they replace
                the widths fixed at construction, and d(loss)/d(sigma) flows.
            center_shift_um: optional (3,) differentiable shift of the trap centre relative to ``coords``' origin.

        Returns:
            (loss, R_per_s, aux): loss = -log(R / 1e3) when a window reaches V_target, else
            20 + 100 (V_target - Vbar(0)) (pushes the visibility ceiling up). With ``R_floor``: loss = log(1 - Vbar)
            at the window where the rate reaches R_floor (aux V_at_Tw), else 20 + 10 log(R_floor / R_pair(T_max)).
        """
        P = self.P
        C_box = C_box.double() * (P['xi'] / XI_PIPELINE)
        beta = torch.as_tensor(beta, dtype=torch.float64, device=self.dev)
        kappa = torch.as_tensor(kappa, dtype=torch.float64, device=self.dev)
        coords = [torch.as_tensor(c, dtype=torch.float64, device=self.dev) for c in coords]
        if sigma_um is None:
            S = self.S
        else:
            sg = torch.as_tensor(sigma_um, dtype=torch.float64, device=self.dev) \
                if not torch.is_tensor(sigma_um) else sigma_um.to(torch.float64)
            S = self.S_unit * sg.reshape(1, 3)
        if center_shift_um is not None:
            cs = torch.as_tensor(center_shift_um, dtype=torch.float64, device=self.dev) \
                if not torch.is_tensor(center_shift_um) else center_shift_um.to(torch.float64)
            S = S + cs.reshape(1, 3)
        pts = torch.stack([S[:, 0], S[:, 1].abs(),
                           S[:, 2].abs() if self.P.get('fold_z') else S[:, 2]], dim=1)
        idx, wts = trilinear_setup(coords, pts)
        C_n = trilinear(C_box, idx, wts).clamp(min=1e-9)
        # ── bin in log C (HOM is phase-blind): continuous bin coordinate, linear assignment ──
        n = C_n.numel()
        KC = int(P['K_C_fixed'])
        lnC = torch.log(C_n)                  # not detached: the assignment carries gradient
        lo, hi = float(P['lnC_lo']), float(P['lnC_hi'])
        t = ((lnC - lo) / ((hi - lo) / KC)).clamp(0.0, KC - 1e-6)
        i0 = t.detach().floor().clamp(0, KC - 2).long()
        fr = (t - i0.to(t.dtype)).clamp(0.0, 1.0)
        ws = 1.0 / n
        z = torch.zeros(KC, dtype=torch.float64, device=self.dev)
        wb = z.scatter_add(0, i0, ws * (1.0 - fr)).scatter_add(0, i0 + 1, ws * fr)
        wC = (z.scatter_add(0, i0, ws * (1.0 - fr) * C_n)
               .scatter_add(0, i0 + 1, ws * fr * C_n))
        m = wb > 1e-12
        wb, Cb = wb[m], wC[m] / wb[m]
        k = self._kernels(Cb, wb, beta, kappa)

        def V_of(T):
            nr, nn = self._counts(k, T)
            return nn / nr.clamp(min=1e-300), nr

        Vt = float(P['V_target'])
        with torch.no_grad():
            T0 = torch.tensor(1e-18, dtype=torch.float64, device=self.dev)
            V_ceil = float(V_of(T0)[0])
            Tg = torch.tensor(np.geomspace(1e-14, self.T_max, int(P['n_scan'])),
                              dtype=torch.float64, device=self.dev)
            scan = [V_of(t) for t in Tg]
            Vs = torch.stack([v for v, _ in scan])
            nr_inf = scan[-1][1]
            V_inf = float(Vs[-1])
            ok = torch.nonzero(Vs >= Vt).flatten()
            mono = bool((Vs[1:] - Vs[:-1] <= 1e-9).all())
            emit = bool(P.get('emit_cycle', False))
            R_inf = float(2 * (self._counts(k, Tg[-1], per_cycle=True)[2] if emit
                               else nr_inf / self.T_att))
        if P.get('R_floor') is not None:
            Rs = torch.stack([2.0 * n / self.T_att for _, n in scan])
            return self._visibility_at_rate(k, V_of, Tg, Rs, dict(V_ceiling=V_ceil, V_inf=V_inf, R_inf=R_inf,
                                                                   monotone=mono), wb, Cb, emit)
        feasible, saturated = V_ceil >= Vt, V_inf >= Vt
        aux_base = self._aux_base(k, wb, Cb, dict(V_ceiling=V_ceil, V_inf=V_inf, R_inf=R_inf, feasible=feasible,
                                                  saturated=saturated, monotone=mono))
        if not feasible:
            # no window reaches V_target: push the ceiling up instead
            Vc_grad = V_of(torch.tensor(1e-18, dtype=torch.float64, device=self.dev))[0]
            loss = 20.0 + 100.0 * (Vt - Vc_grad)
            aux = dict(aux_base, T_w_ns=0.0, kept=0.0, R_per_s=0.0)
            return loss, torch.zeros((), dtype=torch.float64, device=self.dev), aux
        if saturated:
            Tw = torch.tensor(self.T_max, dtype=torch.float64, device=self.dev)
        else:
            with torch.no_grad():                       # bisect the LAST bracket (monotonicity not assumed)
                i = int(ok[-1]); lo, hi = float(Tg[i]), float(Tg[i + 1])
                for _ in range(int(P['n_bisect'])):
                    mid = math.sqrt(lo * hi)
                    if float(V_of(torch.tensor(mid, dtype=torch.float64, device=self.dev))[0]) >= Vt:
                        lo = mid
                    else:
                        hi = mid
                Td = 0.5 * (lo + hi)
                h = 1e-4 * Td
                sl = (float(V_of(torch.tensor(Td + h, dtype=torch.float64, device=self.dev))[0])
                      - float(V_of(torch.tensor(Td - h, dtype=torch.float64, device=self.dev))[0])) / (2 * h)
            Tdt = torch.tensor(Td, dtype=torch.float64, device=self.dev)
            # implicit-function re-attach: value unchanged, dT/dtheta = -(dV/dtheta)/(dV/dT)
            Tw = Tdt - (V_of(Tdt)[0] - Vt) / (sl if abs(sl) > 1e-30 else -1e-30)
        if emit:
            nr, nn, n_rate = self._counts(k, Tw, per_cycle=True)
            R = 2.0 * n_rate
        else:
            nr, nn = self._counts(k, Tw)
            R = 2.0 * nr / self.T_att
        loss = -torch.log(R * 1e-3 + 1e-30)
        with torch.no_grad():
            aux = dict(aux_base, T_w_ns=float(Tw) * 1e9, kept=float(nr / nr_inf.clamp(min=1e-300)),
                       R_per_s=float(R), V_at_Tw=float(nn / nr.clamp(min=1e-300)),
                       # the same design with a flat T_att cycle, and the effective cycle the per-pair model implies
                       R_flat_per_s=float(2.0 * nr / self.T_att),
                       cycle_eff_ns=float(nr / n_rate) * 1e9 if emit else self.T_att * 1e9)
        return loss, R, aux

    def _aux_base(self, k, wb, Cb, head):
        with torch.no_grad():
            return dict(head, tau_emit_mean_ns=float((wb * k['tau']).sum().detach()) * 1e9,
                        eta_mean=float((wb * k['eta']).sum()), e2_mean=float((wb * k['e2']).sum()),
                        hf_leak=self.hl, C_mean=float((wb * Cb).sum()), C_max=float(Cb.max()),
                        tau_mean_ns=float((wb / (Cb * GAMMA)).sum()) * 1e9,
                        n_cells=int(wb.numel()), sigma_nm=self.sigma_nm_xyz)

    def _visibility_at_rate(self, k, V_of, Tg, Rs, head, wb, Cb, emit):
        """The flipped objective: (loss, R, aux) with loss = log(1 - Vbar(T_r*)), R_pair(T_r*) = R_floor."""
        if emit:
            raise ValueError('R_floor is implemented for the flat attempt cycle (emit_cycle=False) only')
        Rf = float(self.P['R_floor'])
        rate = lambda T: 2.0 * V_of(T)[1] / self.T_att
        feasible = float(Rs[-1]) >= Rf
        aux_base = self._aux_base(k, wb, Cb, dict(head, R_floor=Rf, feasible=feasible, saturated=False))
        if not feasible:
            # even the widest window misses the floor: push the full-window rate up
            loss = 20.0 + 10.0 * torch.log(Rf / rate(torch.tensor(self.T_max, dtype=torch.float64, device=self.dev)))
            aux = dict(aux_base, T_w_ns=self.T_max * 1e9, kept=1.0, R_per_s=float(Rs[-1]), V_at_Tw=0.0)
            return loss, torch.zeros((), dtype=torch.float64, device=self.dev), aux
        with torch.no_grad():                           # R grows with the window: bisect the first bracket above
            i = int(torch.nonzero(Rs >= Rf).flatten()[0])
            lo = float(Tg[i - 1]) if i > 0 else 0.0
            hi = float(Tg[i])
            for _ in range(int(self.P['n_bisect'])):
                mid = math.sqrt(lo * hi) if lo > 0 else 0.5 * hi
                if float(rate(torch.tensor(mid, dtype=torch.float64, device=self.dev))) >= Rf:
                    hi = mid
                else:
                    lo = mid
            Td = 0.5 * (lo + hi)
            h = 1e-4 * Td
            sl = (float(rate(torch.tensor(Td + h, dtype=torch.float64, device=self.dev)))
                  - float(rate(torch.tensor(Td - h, dtype=torch.float64, device=self.dev)))) / (2 * h)
        Tdt = torch.tensor(Td, dtype=torch.float64, device=self.dev)
        # implicit-function re-attach: value unchanged, dT/dtheta = -(dR/dtheta)/(dR/dT)
        Tw = Tdt - (rate(Tdt) - Rf) / (sl if abs(sl) > 1e-30 else 1e-30)
        nr, nn = self._counts(k, Tw)
        infid = ((nr - nn) / nr.clamp(min=1e-300)).clamp(min=1e-12)          # 1 - Vbar without the cancellation
        loss = torch.log(infid)
        R = 2.0 * nr / self.T_att
        with torch.no_grad():
            aux = dict(aux_base, T_w_ns=float(Tw) * 1e9, kept=float(nr / (Rs[-1] * self.T_att / 2.0)),
                       R_per_s=float(R), V_at_Tw=1.0 - float(infid), R_flat_per_s=float(R),
                       cycle_eff_ns=self.T_att * 1e9)
        return loss, R, aux
