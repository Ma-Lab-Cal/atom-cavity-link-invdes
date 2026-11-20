"""The pair-rate objective with the exact coincidence model.

Two nodes are each excited by a resonant Gaussian pi pulse (intensity FWHM t_p) every T_att; their photons meet on a
50:50 coupler with a detector on each output, and a coincidence is a detection at each detector with |t_1 - t_2| <= T.
The detection rule is that of the coincidence table (:mod:`atomcavity.coincidence`): 'pairs' counts every (c, d)
detection pair (ideal detectors: the plain HOM correlation), 'first' the first detection of threshold detectors. With
``gate`` = '3sigma' both detectors open three standard deviations of the pulse intensity after the pulse peak
(t_gate = 3 t_p / (2 sqrt(2 ln2)), 101.9 ps for t_p = 80 ps) and record nothing before; with '3sigma_field' three
standard deviations of the field envelope (3 t_p / (2 sqrt(ln2)): 144.1 ps for 80 ps, 216.2 ps for the 120-ps
pulse of the paper). With ``cavity`` = 'explicit' the table is
the exact atom + cavity model (tabulated in kappa too) instead of the bad-cavity one.
Over the thermal cloud (cooperativity C_i in bin i, probability w_i):

    N_ref(T) = sum_ij w_i w_j P_ref,ij(T)                                   coincidences of distinguishable photons
    N_int(T) = sum_ij w_i w_j (1 - h_i)(1 - h_j) [P_ref,ij(T) - P_hom,ij(T)] the part removed by the interference
    Vbar(T) = N_int / N_ref,    R_pair(T) = 2 N_ref(T) / T_att

with P_ref, P_hom exact: the closed-form two-pole single-photon terms plus the tabulated master-equation correction for
the finite pulse (pulse-shaped wavepacket, re-excitation and multi-photon emission, no-photon events).

h_i (optional, ``leak``) is for a qubit encoding that also holds |F=1,mF=1>: the probability that the pulse excites
|F=1,mF=1> -> |F'=2,mF'=2> (sigma+, detuned by 6.568 GHz, relative Rabi frequency 1/sqrt2), its final excited
population plus its scattering during the pulse, gamma (1 + 2 C_i / 3) int P_e dt (the sigma+ channels to |F=1,mF=1>
(1/4) and |F=2,mF=1> (1/12) are cavity enhanced). For plain HOM interference of atoms prepared in |F=2,mF=2> there is
no leak (sigma+ light couples |F=2,mF=2> only to |F'=3,mF'=3>), so h = 0.

``hidden_doubles`` (gated, explicit-cavity tables only) charges the double excitations the gate hides. A detected
photon whose atom already emitted earlier in the round (any channel: an early photon the gate rejects, or a free-space
photon) leaves a record of which node was bright, so in a heralded-entanglement link (Barrett-Kok) that herald carries
no coherence; HOM counts never see it (the early photon is not detected). With q_i(C_i, kappa) the fraction of node i's
detected photons after the gate that are not clean (:mod:`atomcavity.barrett_kok`: clean = the only quantum jump of
the round, the bright-node amplitude chi), the Barrett-Kok coherence of a pair is (1 - q_i)(1 - q_j) times its mode
overlap, so the interference term is weighted as by the leak: 1 - h_i -> (1 - h_i)(1 - q_i), with q over the whole
photon (the coincidence window selects delays, not arrival times). Against the exact clean-photon interference (the HOM
double integral of the clean amplitudes) this weight is within -1.3e-3 to +5.6e-4 of exact per pair for coincidence
windows 20 ps - 30 ns (C 0.5-100, kappa/2pi 7-30 GHz, 120 ps; high for strongly unequal pairs), <= 4e-4 over a trap
cloud. q depends on C and kappa only, tabulated per
pulse length and gate in ``data/q_tp{t_p}_gate{gate}.npz`` and interpolated as D (Catmull-Rom in ln C and ln kappa).

``dark_nojump`` (with ``hidden_doubles``) also charges the dark atom of the link. In Barrett-Kok each atom is dark
(|F=1,mF=1>) in one of the two rounds, and the pulse can still scatter off it (through |F'=2,mF'=2>, 6.57 GHz above
the carrier, which leaves a which-node record) or coherently Raman-transfer it to |F=2,mF=1> (out of the Bell
subspace). The coherence of a pair is then (1/4) s_i s_j |O_ij|^2 (:mod:`atomcavity.barrett_kok`), with s the
probability that the dark atom stays in |F=1,mF=1> with no jump, so the weight becomes 1 - h_i -> (1 - h_i)(1 - q_i)
s_i. s depends on C and kappa only, read from the Barrett-Kok single-node table ``data/bk_tp{t_p}_gate{gate}.npz`` and
interpolated the same way. The dark atom's other Barrett-Kok terms (where it ends after a jump, R/U/W, and its
detected leak photons) are not of this per-node form and are not charged.

The objectives are those of :mod:`atomcavity.objective`: the rate at the widest window with Vbar >= V_target, or (with
``R_floor``) the visibility at the narrowest window with R_pair >= R_floor; the window enters the gradient by implicit
differentiation.

The cloud is given as sample positions (n, 3) in the frame of the cooperativity box and normalized weights (n,), the
importance weights of the Boltzmann distribution in the simulated trap (:meth:`atomcavity.tweezer.TweezerCloud.
boltzmann_samples`), so the gradient reaches the trap through the weights. C is interpolated tricubically (Catmull-Rom)
on the box, whose y axis starts on the y = 0 mirror plane (C is folded evenly in y), and binned in ln C on fixed edges
with linear assignment.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from pathlib import Path

from .coincidence import DATA, CoincidenceTable, _stencil
from .constants import GAMMA_RB
from .objective import em1

GAMMA = float(GAMMA_RB)
# Hyperfine leak of the pi pulse, h(C) = h_end + h_scat (1 + 2C/3), computed for each pulse length (never
# interpolated): final |F'=2,mF'=2> population, and gamma * int P dt over the pulse. Only for encodings with |F=1,mF=1>.
LEAK = {100.0: (8.5668e-4, 1.951e-4)}

# The bins span [-5.875, 4.875] in ln C, one table step inside each end of the gated table's [-6, 5], where the
# bicubic stencil is complete (in the last step it is clamped and the interpolation error rises from 1e-6 to 4e-4 in
# Vbar); K_C = 75 keeps the earlier bin width (96 bins on [-7, 7]): 0.145 in ln C
DEFAULTS = dict(V_target=0.99, T_att_us=5.0, t_p_ps=80.0, T_w_max_ns=30.0, eta_fib=0.99, K_C=75, lnC_lo=-5.875,
                lnC_hi=4.875, n_scan=192, n_bisect=60, R_floor=None, rule='pairs', gate='3sigma', leak=False,
                cavity=None, hidden_doubles=False, dark_nojump=False)


class LnTable:
    """f(C, kappa) from a table (n_kappa, nC) on uniform ln C and ln kappa grids: Catmull-Rom in ln kappa, then in ln C
    (as the coincidence table), differentiable in C."""

    def __init__(self, path, key, t_p_ps, gate, t_gate, device='cpu'):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'no {key} table {path}')
        z = np.load(path)
        if abs(float(z['tp']) * 1e12 - t_p_ps) > 1e-6 or str(z['gate']) != gate or abs(float(z['t_gate']) - t_gate) > 1e-18:
            raise ValueError(f'{path} is for t_p {float(z["tp"]) * 1e12} ps, gate {z["gate"]} ({float(z["t_gate"])} s)')
        self.key = key
        self.lnC = torch.tensor(z['lnC'], dtype=torch.float64, device=device)
        self.lnk = torch.tensor(z['lnkappa'], dtype=torch.float64, device=device)
        self.f = torch.tensor(z[key], dtype=torch.float64, device=device)           # (n_kappa, nC)
        if self.f.shape != (len(self.lnk), len(self.lnC)):
            raise ValueError(f'{path}: {key} has shape {tuple(self.f.shape)}, not (n_kappa, nC)')
        self.dlnC, self.dlnk = float(self.lnC[1] - self.lnC[0]), float(self.lnk[1] - self.lnk[0])
        if not (np.allclose(np.diff(z['lnC']), self.dlnC, rtol=1e-9, atol=0)
                and np.allclose(np.diff(z['lnkappa']), self.dlnk, rtol=1e-9, atol=0)):
            raise ValueError(f'{path}: the ln C and ln kappa grids must be uniform')

    def __call__(self, Cb, kappa):
        lC = torch.log(Cb)
        lk = torch.log(torch.as_tensor(kappa, dtype=torch.float64, device=Cb.device))
        if (float(lC.min()) < float(self.lnC[0]) - 1e-9 or float(lC.max()) > float(self.lnC[-1]) + 1e-9
                or not float(self.lnk[0]) - 1e-9 <= float(lk) <= float(self.lnk[-1]) + 1e-9):
            raise ValueError(f'cooperativity or kappa outside the {self.key} table')
        ik, wk = _stencil(((lk - self.lnk[0]) / self.dlnk).reshape(1), len(self.lnk))
        fk = (self.f[ik[0]] * wk[0][:, None]).sum(0)                                   # (nC,) at this kappa
        ic, wc = _stencil((lC - self.lnC[0]) / self.dlnC, len(self.lnC))
        return (fk[ic] * wc).sum(-1)


class HiddenDoubles(LnTable):
    """q(C, kappa) of ``hidden_doubles``."""

    def __init__(self, t_p_ps, gate, t_gate, device='cpu', path=None):
        super().__init__(path or DATA / f'q_tp{t_p_ps:.0f}_gate{gate}.npz', 'q', t_p_ps, gate, t_gate, device)


class DarkNoJump(LnTable):
    """s(C, kappa) of ``dark_nojump``: the dark atom's no-jump probability, from the Barrett-Kok single-node table."""

    def __init__(self, t_p_ps, gate, t_gate, device='cpu', path=None):
        super().__init__(path or DATA / f'bk_tp{t_p_ps:.0f}_gate{gate}.npz', 's', t_p_ps, gate, t_gate, device)


def tricubic(V, axes, pts):
    """V at points (n, 3) from samples (nx, ny, nz) on uniform axes; Catmull-Rom in each axis, indices clamped at the
    faces. Differentiable in V (and in pts)."""
    idw = []
    for ax, p in zip(axes, pts.unbind(-1)):
        d = float(ax[1] - ax[0])
        idw.append(_stencil((p - ax[0]) / d, len(ax)))
    (ix, wx), (iy, wy), (iz, wz) = idw
    vals = V[ix[:, :, None, None], iy[:, None, :, None], iz[:, None, None, :]]           # (n, 4, 4, 4)
    w = wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :]
    return (vals * w).sum((1, 2, 3))


def tricubic_even_y(C_box, coords, pts):
    """C at points (n, 3) from the box (nx, ny, nz) on uniform axes (X, Y, Z), Y[0] = 0 on the mirror plane; C is
    extended evenly to y < 0. Catmull-Rom in each axis, indices clamped at the box faces."""
    X, Y, Z = coords
    if abs(float(Y[0])) > 1e-9 * max(1.0, abs(float(Y[1]))):
        raise ValueError(f'the C box must start on the y = 0 mirror plane (Y[0] = {float(Y[0])})')
    Cf = torch.cat([torch.flip(C_box[:, 1:, :], dims=[1]), C_box], dim=1)
    Yf = torch.cat([-torch.flip(Y[1:], dims=[0]), Y])
    return tricubic(Cf, (X, Yf, Z), pts)


class ObjectiveV6:
    """Pair rate at fixed visibility (or visibility at fixed rate) with the exact coincidence model.

    Args:
        params (dict): Overrides of ``DEFAULTS``.
        device: Torch device for the float64 arithmetic.
    """

    def __init__(self, params=None, device='cpu'):
        self.P = dict(DEFAULTS, **(params or {}))
        self.dev = device
        tp = float(self.P['t_p_ps'])
        self.table = CoincidenceTable(tp, self.P['rule'], device=device, gate=self.P['gate'], cavity=self.P['cavity'])
        # every term of the 'pairs' table scales as (beta eta_fib)^2, so another eta_fib is the table at beta scaled by
        # eta_fib / table.eta_fib; the other rules hold their own eta_fib
        self.eta_scale = float(self.P['eta_fib']) / self.table.eta_fib
        if abs(self.eta_scale - 1.0) > 1e-12 and self.P['rule'] != 'pairs':
            raise ValueError('eta_fib differs from the coincidence table')
        if self.P['leak']:
            if tp not in LEAK:
                raise ValueError(f'no leak probability computed for t_p = {tp} ps')
            self.h_end, self.h_scat = LEAK[tp]
        else:
            self.h_end = self.h_scat = 0.0
        self.T_att = self.P['T_att_us'] * 1e-6
        self.T_max = self.P['T_w_max_ns'] * 1e-9
        # Gated detectors: the closed-form photon is the amplitude after the gate, f(t + t_gate) = sum_p U_p e^{u_p
        # t_gate} e^{u_p t} (time measured from the gate; the table's D is relative to the same gated closed form)
        self.t_gate = float(self.table.t_gate or 0.0)
        self.hidden = None
        if self.P['hidden_doubles']:
            if self.P['cavity'] != 'explicit' or not self.t_gate:
                raise ValueError('hidden_doubles needs gated detectors and the explicit-cavity table')
            self.hidden = HiddenDoubles(tp, self.P['gate'], self.t_gate, device=device)
        self.dark = None
        if self.P['dark_nojump']:
            if self.hidden is None:
                raise ValueError('dark_nojump needs hidden_doubles')
            self.dark = DarkNoJump(tp, self.P['gate'], self.t_gate, device=device)

    def leak(self, Cb):
        return self.h_end + self.h_scat * (1.0 + 2.0 * Cb / 3.0)

    # ── cloud -> bins ────────────────────────────────────────────────────────────────────────────────────────────
    def bins(self, C_box, coords, pos, w):
        """(C per bin, weight per bin) from cloud samples ``pos`` (n, 3) with normalized weights ``w`` (n,)."""
        KC = int(self.P['K_C']); lo, hi = float(self.P['lnC_lo']), float(self.P['lnC_hi'])
        # samples beyond the bin range (C < e^lo: collection < 0.3%; C > e^hi: weight logged) are clamped to its ends
        C_raw = tricubic_even_y(C_box, coords, pos)
        with torch.no_grad():
            self._clamped = (float((w * (C_raw < math.exp(lo))).sum()), float((w * (C_raw > math.exp(hi))).sum()))
        C_n = C_raw.clamp(min=math.exp(lo), max=math.exp(hi))
        t = ((torch.log(C_n) - lo) / ((hi - lo) / (KC - 1))).clamp(0.0, KC - 1 - 1e-9)
        i0 = t.detach().floor().clamp(0, KC - 2).long()
        fr = (t - i0.to(t.dtype)).clamp(0.0, 1.0)
        z = torch.zeros(KC, dtype=torch.float64, device=C_box.device)
        wb = z.scatter_add(0, i0, w * (1 - fr)).scatter_add(0, i0 + 1, w * fr)
        wC = z.scatter_add(0, i0, w * (1 - fr) * C_n).scatter_add(0, i0 + 1, w * fr * C_n)
        m = wb > 1e-15
        return wC[m] / wb[m], wb[m], C_n

    # ── single-photon two-pole kernels ──────────────────────────────────────────────────────────────────────────
    def _kernels(self, Cb, wb, beta, kappa):
        eta = beta * Cb / (1.0 + Cb) * self.P['eta_fib']
        g = torch.sqrt((Cb * kappa * GAMMA / 4.0).clamp(min=1e-30))
        b = 0.5 * (GAMMA + kappa)
        disc2 = b * b - 4.0 * (0.25 * GAMMA * kappa + g * g)
        disc = torch.sqrt(torch.complex(disc2, torch.zeros_like(disc2)))
        u = torch.stack([0.5 * (-b + disc), 0.5 * (-b - disc)], -1)              # (K, 2) poles
        sig = torch.tensor([1.0, -1.0], dtype=torch.float64, device=Cb.device)
        Z = (-(sig[:, None] * sig[None, :]) / (u[:, :, None] + u.conj()[:, None, :])).real.sum((-2, -1))
        U = (sig[None, :] / torch.sqrt(Z.clamp(min=1e-300))[:, None]).to(u.dtype)  # f = sum_p U_p e^{u_p t}, |f| = 1
        if self.t_gate:
            U = U * torch.exp(u * self.t_gate)                                    # the part after the gate
        a = (U[:, :, None] * U.conj()[:, None, :]).reshape(len(U), -1)
        al = (u[:, :, None] + u.conj()[:, None, :]).reshape(len(u), -1)
        hc = (U[:, None, :, None] * U.conj()[None, :, None, :]).reshape(len(U), len(U), -1)
        hr = (u[:, None, :, None] + u.conj()[None, :, None, :]).reshape(len(u), len(u), -1)
        Kpp = -(a[:, None, :, None] * a.conj()[None, :, None, :]) / (al[:, None, :, None] + al.conj()[None, :, None, :])
        Khh = -(hc[..., :, None] * hc.conj()[..., None, :]) / (hr[..., :, None] + hr.conj()[..., None, :])
        h = self.leak(Cb)
        q = self.hidden(Cb, kappa) if self.hidden is not None else torch.zeros_like(Cb)
        s = self.dark(Cb, kappa) if self.dark is not None else torch.ones_like(Cb)
        h = 1.0 - (1.0 - h) * (1.0 - q) * s
        we, wl = wb * eta, wb * eta * (1.0 - h)
        return dict(eta=eta, h=h, q=q, s=s, al=al, hr=hr, W=we[:, None] * we[None, :], Wl=wl[:, None] * wl[None, :],
                    Kpp_m=Kpp.sum(-1), Kpp_n=Kpp.sum(-2), Khh_m=Khh.sum(-1), Khh_n=Khh.sum(-2))

    def _counts(self, k, D, T):
        """N_ref(T), N_int(T) for a scalar tensor T; D = (D_ref with w w, D_ref - D_hom with w(1-h) w(1-h)) curves."""
        E = em1(k['al'] * T)
        Ipp = T * (torch.einsum('ijm,im->ij', k['Kpp_m'], E) + torch.einsum('ijn,jn->ij', k['Kpp_n'], E.conj())).real
        Eh = em1(k['hr'] * T)
        Ihh = T * (torch.einsum('ijm,ijm->ij', k['Khh_m'], Eh) + torch.einsum('ijn,ijn->ij', k['Khh_n'], Eh.conj())).real
        dref = self.table.at_T(D[0], T)[0]
        dint = self.table.at_T(D[1], T)
        N_ref = 0.5 * (k['W'] * Ipp).sum() + dref
        N_int = 0.5 * (k['Wl'] * Ihh).sum() + (dint[0] - dint[1])
        return N_ref, N_int

    def prepare(self, C_box, coords, beta, kappa, pos, w):
        C_box = C_box.double()
        beta = torch.as_tensor(beta, dtype=torch.float64, device=self.dev)
        kappa = torch.as_tensor(kappa, dtype=torch.float64, device=self.dev)
        coords = [torch.as_tensor(c, dtype=torch.float64, device=self.dev) for c in coords]
        pos = torch.as_tensor(pos, dtype=torch.float64, device=self.dev)
        w = torch.as_tensor(w, dtype=torch.float64, device=self.dev)
        Cb, wb, C_n = self.bins(C_box, coords, pos, w)
        k = self._kernels(Cb, wb, beta, kappa)
        bt = beta * self.eta_scale
        D = (self.table.pair_curves(Cb, wb, wb, bt, kappa=kappa),
             self.table.pair_curves(Cb, wb * (1 - k['h']), wb * (1 - k['h']), bt, kappa=kappa))
        return Cb, wb, C_n, k, D

    def __call__(self, C_box, coords, beta, kappa, pos, w):
        """(loss, R_per_s, aux); see :class:`atomcavity.objective.ObjectiveV5` for the loss conventions."""
        P = self.P
        Cb, wb, C_n, k, D = self.prepare(C_box, coords, beta, kappa, pos, w)
        dev = self.dev
        tt = lambda x: torch.tensor(float(x), dtype=torch.float64, device=dev)

        def V_of(T):
            nr, ni = self._counts(k, D, T)
            return ni / nr.clamp(min=1e-300), nr

        with torch.no_grad():
            Tg = np.geomspace(1e-12, self.T_max, int(P['n_scan']))
            scan = [V_of(tt(T)) for T in Tg]
            Vs = np.array([float(v) for v, _ in scan]); Ns = np.array([float(n) for _, n in scan])
            Rs = 2.0 * Ns / self.T_att
            aux = dict(V_max=float(Vs.max()), V_small=float(Vs[0]), V_ceiling=float(Vs[0]), V_inf=float(Vs[-1]),
                       R_inf=float(Rs[-1]), w_C_below=self._clamped[0], w_C_above=self._clamped[1],
                       eta_mean=float((wb * k['eta']).sum()), h_mean=float((wb * k['h']).sum()),
                       q_mean=float((wb * k['eta'] * k['q']).sum() / (wb * k['eta']).sum()),
                       dark_mean=float((wb * k['eta'] * (1.0 - k['s'])).sum() / (wb * k['eta']).sum()),
                       C_mean=float((wb * Cb).sum()), C_max=float(Cb.max()), n_cells=int(wb.numel()),
                       C_ratio_p95_p05=float(_wquant(C_n, w, 0.95) / _wquant(C_n, w, 0.05)))
        if P.get('R_floor') is not None:
            return self._visibility_at_rate(k, D, V_of, Tg, Rs, aux, Vs)
        Vt = float(P['V_target'])
        ok = np.nonzero(Vs >= Vt)[0]
        if len(ok) == 0:
            # no window reaches V_target: push the best visibility up
            Vm = V_of(tt(Tg[int(np.argmax(Vs))]))[0]
            loss = 20.0 + 100.0 * (Vt - Vm)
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
                    if float(V_of(tt(mid))[0]) >= Vt:
                        lo = mid
                    else:
                        hi = mid
                Td = 0.5 * (lo + hi)
                hh = 1e-4 * Td
                sl = (float(V_of(tt(Td + hh))[0]) - float(V_of(tt(Td - hh))[0])) / (2 * hh)
            Tdt = tt(Td)
            Tw = Tdt - (V_of(Tdt)[0] - Vt) / (sl if abs(sl) > 1e-30 else -1e-30)
        nr, ni = self._counts(k, D, Tw)
        R = 2.0 * nr / self.T_att
        loss = -torch.log(R * 1e-3 + 1e-30)
        with torch.no_grad():
            aux.update(feasible=True, T_w_ns=float(Tw) * 1e9, kept=float(nr) / float(Ns[-1]), R_per_s=float(R),
                       V_at_Tw=float(ni / nr))
        return loss, R, aux

    def _visibility_at_rate(self, k, D, V_of, Tg, Rs, aux, Vs=None):
        """loss log(1 - Vbar) at the narrowest window with R_pair >= R_floor. That is the highest visibility at this
        rate only while Vbar does not rise again at wider windows (true of every design so far: the peak of Vbar(T)
        lies below the window); ``V_rises_beyond`` in aux flags the scan points beyond the window that are higher."""
        Rf = float(self.P['R_floor']); dev = self.dev
        tt = lambda x: torch.tensor(float(x), dtype=torch.float64, device=dev)
        rate = lambda T: 2.0 * V_of(T)[1] / self.T_att
        if float(Rs[-1]) < Rf:
            loss = 20.0 + 10.0 * torch.log(Rf / rate(tt(self.T_max)))
            return loss, torch.zeros((), dtype=torch.float64, device=dev), dict(aux, feasible=False, R_floor=Rf,
                                                                                  T_w_ns=self.T_max * 1e9, kept=1.0,
                                                                                  R_per_s=float(Rs[-1]), V_at_Tw=0.0)
        with torch.no_grad():                           # R grows with the window: bisect the first bracket above
            i = int(np.nonzero(Rs >= Rf)[0][0])
            lo = float(Tg[i - 1]) if i > 0 else 0.0
            hi = float(Tg[i])
            for _ in range(int(self.P['n_bisect'])):
                mid = math.sqrt(lo * hi) if lo > 0 else 0.5 * hi
                if float(rate(tt(mid))) >= Rf:
                    hi = mid
                else:
                    lo = mid
            Td = 0.5 * (lo + hi)
            hh = 1e-4 * Td
            sl = (float(rate(tt(Td + hh))) - float(rate(tt(Td - hh)))) / (2 * hh)
        Tdt = tt(Td)
        Tw = Tdt - (rate(Tdt) - Rf) / (sl if abs(sl) > 1e-30 else 1e-30)
        nr, ni = self._counts(k, D, Tw)
        infid = ((nr - ni) / nr.clamp(min=1e-300)).clamp(min=1e-12)
        loss = torch.log(infid)
        R = 2.0 * nr / self.T_att
        with torch.no_grad():
            aux.update(feasible=True, R_floor=Rf, T_w_ns=float(Tw) * 1e9, kept=float(nr) / (float(Rs[-1]) * self.T_att / 2),
                       R_per_s=float(R), V_at_Tw=1.0 - float(infid))
            if Vs is not None:
                beyond = Vs[Tg > float(Tw)]
                v_b = float(beyond.max()) if beyond.size else aux['V_at_Tw']
                aux.update(V_max_beyond=v_b, V_rises_beyond=bool(1.0 - v_b < float(infid) * (1.0 - 1e-6)))
        return loss, R, aux


def _wquant(x, w, q):
    """Weighted quantile of samples x with weights w."""
    with torch.no_grad():
        o = torch.argsort(x)
        c = torch.cumsum(w[o], 0)
        return float(x[o][torch.searchsorted(c, torch.tensor(q * float(c[-1]), dtype=c.dtype, device=c.device)).clamp(max=len(x) - 1)])
