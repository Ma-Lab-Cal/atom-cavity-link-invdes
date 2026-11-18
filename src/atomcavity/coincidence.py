"""Exact two-node coincidence counts: closed-form single-photon terms plus a tabulated master-equation correction.

For one pair of nodes (cooperativities C_i, C_j, waveguide fraction beta) the probability per attempt of a coincidence,
one detection at each output of the 50:50 coupler with |t_1 - t_2| <= T, is

    P_ref,ij(T) = S_ref,ij(T) + D_ref,ij(T)        photons in orthogonal modes (the reference)
    P_hom,ij(T) = S_hom,ij(T) + D_hom,ij(T)        photons in the same mode (Hong-Ou-Mandel)

S is the single-photon term for an instantaneous excitation, exact for the two-pole (atom + cavity) amplitude f_i:

    S_ref,ij(T) = (1/2) eta_i eta_j int_{-T}^{T} P_ij(tau) dtau,    P_ij(tau) = int |f_i(t)|^2 |f_j(t - tau)|^2 dt
    S_hom,ij(T) = S_ref,ij(T) - (1/2) eta_i eta_j int_{-T}^{T} H_ij(tau) dtau,
                  H_ij(tau) = Re int f_i(t) f_j*(t) f_i*(t - tau) f_j(t - tau) dt.

D is everything the finite excitation pulse adds: the pulse-shaped single-photon wavepacket, re-excitation (two photons
from one node, alone or with the other node's photon), the probability of no photon, and the detection rule. It is
computed once from the driven master equation of two cycling atoms (|F=2,mF=2> -> |F'=3,mF'=3>, bad-cavity limit, total
decay gamma (1 + C), detected decay gamma C beta eta_fib), excited by a resonant Gaussian pi pulse
(``master_equation.coincidences``, relative drive phase averaged over four phases, which is exact: no harmonic above
e^{2 i phi} appears), minus the same S evaluated for exponential amplitudes. The detection rule is part of the table:
  'pairs': every (c, d) detection pair is counted (ideal detectors, no dead time, no gate): the plain HOM correlation.
           Every term is then proportional to beta^2 (each jump operator scales as sqrt(beta) and the no-jump
           evolution does not depend on beta), so the table holds beta = 1 and is scaled by beta^2 exactly.
  'first': threshold detectors that register their first detection in each attempt; tabulated at beta = 0.90, 0.95,
           1.00 and interpolated quadratically in beta.
With gated detectors (``gate``) both P and S count only detections after t_gate: the closed form is that of the
amplitude after the gate, f(t + t_gate), which for exponentials is e^{-(Gamma_i + Gamma_j) t_gate} S.
The table (``data/coinc_{rule}_tp*[_gate*].npz``) holds D on a grid in ln C_i, ln C_j (step 0.125, ln C in [-6, 4]; [-6, 5] for the gated 'pairs' table) and T (96
points, 10 ps - 30 ns); it is interpolated bicubically in (ln C_i, ln C_j) and with a cubic in ln T, all
differentiable. Below the first T point D is scaled linearly in T (D -> 0 as T -> 0).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parent / 'data'


def _cubic_weights(t):
    """Catmull-Rom weights for the four samples around a fractional position t in [0, 1): (..., 4)."""
    t2, t3 = t * t, t * t * t
    return torch.stack([-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t,
                        0.5 * t3 - 0.5 * t2], dim=-1)


def _stencil(u, n):
    """Lower index i0 (stencil i0-1 .. i0+2, clamped) and Catmull-Rom weights for grid coordinate u (in cells)."""
    u = u.clamp(0.0, n - 1.0)
    i0 = torch.clamp(torch.floor(u.detach()).long(), 0, n - 2)
    t = u - i0.to(u.dtype)
    idx = torch.stack([i0 - 1, i0, i0 + 1, i0 + 2], dim=-1).clamp(0, n - 1)
    return idx, _cubic_weights(t)


class CoincidenceTable:
    """The tabulated master-equation correction D for one pulse length and detection rule."""

    def __init__(self, t_p_ps=100.0, rule='first', device='cpu', path=None, gate=None, cavity=None):
        """gate: None (ungated detectors), '3sigma' (both detectors open 3 standard deviations of the pulse
        intensity after its peak) or '3sigma_field' (3 standard deviations of the field envelope, 144.1 ps at 80 ps). cavity: None (D from the bad-cavity master equation) or 'explicit' (D from the
        explicit atom + cavity model, tabulated also in ln kappa; :meth:`pair_curves` then needs kappa)."""
        tag = f'_gate{gate}' if gate else ''
        ctag = {None: '', 'explicit': '_cav'}[cavity]
        path = Path(path) if path else DATA / f'coinc_{rule}_tp{t_p_ps:.0f}{tag}{ctag}.npz'
        if not path.exists():
            raise FileNotFoundError(f'no coincidence table {path}: generate it with scripts/make_coincidence_tables.py '
                                    f'(the tables are never interpolated in the pulse length)')
        z = np.load(path)
        if abs(float(z['tp']) * 1e12 - t_p_ps) > 1e-6 or str(z['rule']) != rule:
            raise ValueError(f'{path} is for t_p = {float(z["tp"]) * 1e12} ps, rule {z["rule"]}')
        z_gate = str(z['gate']) if 'gate' in z.files else ''
        if z_gate != (gate or ''):
            raise ValueError(f'{path} is for gate {z_gate or "none"}, not {gate or "none"}')
        self.gate = gate
        self.t_gate = float(z['t_gate']) if 'gate' in z.files and z_gate else None
        if self.t_gate is not None and not bool(z.get('S_gated', False)):
            raise ValueError(f'{path}: a gated table must refer D to the gated closed form (S_gated)')
        self.eta_fib = float(z['eta_fib'])
        self.rule = str(z['rule'])
        if len(z['phases']) != 4:
            raise ValueError(f'{path}: the drive phase must be averaged over four phases (has {len(z["phases"])})')
        self.lnC = torch.tensor(z['lnC'], dtype=torch.float64, device=device)
        self.beta = torch.tensor(z['beta'], dtype=torch.float64, device=device)
        self.lnT = torch.tensor(np.log(z['T']), dtype=torch.float64, device=device)
        self.T = torch.tensor(z['T'], dtype=torch.float64, device=device)
        # (2, n_beta, nC, nC, nT): ref, hom; with a kappa axis (2, n_kappa, nC, nC, nT) and a single beta
        self.D = torch.tensor(np.stack([z['D_ref'], z['D_hom']]), dtype=torch.float64, device=device)
        self.cavity = cavity
        if ('lnkappa' in z.files) != (cavity == 'explicit'):
            raise ValueError(f'{path}: kappa axis {"lnkappa" in z.files} does not match cavity={cavity}')
        if cavity == 'explicit':
            if len(z['beta']) != 1 or rule != 'pairs':
                raise ValueError('the explicit-cavity table is for rule pairs at a single beta')
            self.lnk = torch.tensor(z['lnkappa'], dtype=torch.float64, device=device)
            self.dlnk = float(self.lnk[1] - self.lnk[0])
            if not np.allclose(np.diff(z['lnkappa']), self.dlnk, rtol=1e-9, atol=0):
                raise ValueError(f'{path}: the ln kappa grid must be uniform')
        self.dlnC = float(self.lnC[1] - self.lnC[0])
        self.dlnT = float(self.lnT[1] - self.lnT[0])

    def check_range(self, Cb, beta):
        lo, hi = float(torch.exp(self.lnC[0])), float(torch.exp(self.lnC[-1]))
        b0, b1 = float(self.beta[0]), float(self.beta[-1])
        c = Cb.detach()
        if float(c.min()) < lo * 0.999 or float(c.max()) > hi * 1.001:
            raise ValueError(f'cooperativity {float(c.min()):.3g}..{float(c.max()):.3g} outside the table '
                             f'({lo:.3g}..{hi:.3g})')
        if len(self.beta) > 1 and not (b0 - 1e-9 <= float(beta) <= b1 + 1e-9):
            raise ValueError(f'beta {float(beta):.4f} outside the table ({b0}..{b1})')
        if not 0.0 < float(beta) <= 1.0 + 1e-9:
            raise ValueError(f'beta {float(beta):.4f} outside (0, 1]')

    def kappa_slice(self, kappa):
        """D at cavity decay rate kappa (rad/s): Catmull-Rom in ln kappa, differentiable; (2, 1, nC, nC, nT)."""
        k = torch.as_tensor(kappa, dtype=torch.float64, device=self.D.device)
        lk = torch.log(k)
        lo, hi = float(self.lnk[0]), float(self.lnk[-1])
        if not (lo - 1e-9 <= float(lk) <= hi + 1e-9):
            raise ValueError(f'kappa/2pi = {float(k) / 2 / np.pi / 1e9:.3f} GHz outside the explicit-cavity table '
                             f'({np.exp(lo) / 2 / np.pi / 1e9:.3f}..{np.exp(hi) / 2 / np.pi / 1e9:.3f} GHz)')
        idx, w = _stencil(((lk - self.lnk[0]) / self.dlnk).reshape(1), len(self.lnk))
        return (self.D[:, idx[0]] * w[0][None, :, None, None, None]).sum(1, keepdim=True)

    def pair_curves(self, Cb, wa, wb, beta, kappa=None):
        """sum_ij wa_i wb_j D_ij(T_k) on the table's T grid: (2, nT) (ref, hom), differentiable in Cb, the weights and
        beta (and kappa for the explicit-cavity table). wa, wb: (K,) weights of the two nodes (they differ when
        per-node factors such as the leak enter)."""
        self.check_range(Cb, beta)
        u = (torch.log(Cb) - self.lnC[0]) / self.dlnC
        idx, w = _stencil(u, len(self.lnC))                                   # (K, 4)
        bg = self.beta
        b = torch.as_tensor(beta, dtype=torch.float64, device=Cb.device)
        if self.cavity == 'explicit':
            if kappa is None:
                raise ValueError('the explicit-cavity table needs kappa')
            D = self.kappa_slice(kappa)
        else:
            D = self.D
        if len(bg) == 1:                                                      # 'pairs': exactly proportional to beta^2
            if self.rule != 'pairs':
                raise ValueError(f'a single-beta table is exact only for rule pairs (this one: {self.rule})')
            Db = D[:, 0] * (b / bg[0]) ** 2                                   # (2, nC, nC, nT)
        else:                                                                 # quadratic through the three samples
            L = torch.stack([(b - bg[1]) * (b - bg[2]) / ((bg[0] - bg[1]) * (bg[0] - bg[2])),
                             (b - bg[0]) * (b - bg[2]) / ((bg[1] - bg[0]) * (bg[1] - bg[2])),
                             (b - bg[0]) * (b - bg[1]) / ((bg[2] - bg[0]) * (bg[2] - bg[1]))])
            Db = torch.einsum('b,xbijt->xijt', L, self.D)                     # (2, nC, nC, nT)
        # bicubic in (ln C_i, ln C_j), contracted with the node weights: A_i = sum_a w_ia Db[:, idx_ia, ...]
        Ai = (Db[:, idx, :, :] * w[None, :, :, None, None]).sum(2)            # (2, K, nC, nT)
        Ai = torch.einsum('k,xkjt->xjt', wa, Ai)                              # (2, nC, nT)
        Aj = (Ai[:, idx, :] * w[None, :, :, None]).sum(2)                    # (2, K, nT)
        return torch.einsum('k,xkt->xt', wb, Aj)

    def at_T(self, curves, T):
        """Cubic interpolation in ln T of pair_curves output (2, nT) at scalar T (tensor); linear in T below the grid."""
        T = torch.as_tensor(T, dtype=torch.float64, device=curves.device)
        if float(T) > float(self.T[-1]) * (1 + 1e-3):         # (the window search's slope step may reach 1e-4 past)
            raise ValueError(f'window {float(T):.3e} s beyond the table ({float(self.T[-1]):.3e} s)')
        T0 = self.T[0]
        if float(T) <= float(T0):
            return curves[:, 0] * (T / T0)
        u = (torch.log(T) - self.lnT[0]) / self.dlnT
        idx, w = _stencil(u, len(self.lnT))
        return (curves[:, idx] * w[None, :]).sum(-1)
