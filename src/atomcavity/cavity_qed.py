"""From the simulated cavity field to the pair-rate loss.

The differentiable field solve returns windowed-DFT phasors X_k on a 17-bin frequency grid centred on the tracked
resonance. They are normalised by the source spectrum, E_k = X_k / S_k, and reduced to

    U_k      = sym_factor * sum eps |E_k|^2 dV                         (mode energy, full device, um^3)
    w_k      = U_k L_k / sum_j U_j L_j                                 (energy weights, Lorentzian pole filter)
    g^2(r)   = d^2 / (2 hbar eps0) sum_k w_k omega_k u_k(r) / U_k      (u = |E_x - i E_y|^2 / 2, sigma+)
    kappa_wg = s_wg  sum_k w_k P_wg,k  / (eps0 U_k / 2)                 (guided power through the output port)
    kappa    = s_tot sum_k w_k P_out,k / (eps0 U_k / 2)                 (outward Poynting flux through the box)
    beta     = kappa_wg / kappa,   C(r) = 4 g^2(r) / (kappa gamma)

on the atom box. The scales s_wg and s_tot are set every iteration so that kappa and beta equal the ring-down values
at this geometry while the gradient flows through the field proxies. C on the box, beta and kappa then go to the
pair-rate objective (:mod:`atomcavity.objective`, or :mod:`atomcavity.objective_v6` with the Boltzmann cloud), which
samples the thermal atom cloud and returns the loss.

With ``score_dft`` beta and kappa are the proxies themselves, so the score is the function the adjoint
differentiates; the ring-down only sets the resonance bin and the re-pin. Both proxies are then powers in one unit:

    beta = P_g / P_box,   kappa = s_tot P_box / U,   P_g = |B(F, m)|^2 / B(m, m),
    B(F, G) = 1/4 sum (E_F x H_G* + E_G* x H_F) . n dA   on the port plane (the box's x_lo face, n = -x),

the forward guided power: the projection of the port-plane field F on the forward feeder mode m under the Hermitian
form whose diagonal is the Poynting flux (H from E by the box-flux operator). m is the field of a uniform copy of the
port cross-section far from its source, with this detector and this operator (``port_mode``, from
``betacheck.dft_port_factor``); s_tot is a unit constant (the ring-down's kappa / P_box U at the starting design;
0.25 % across the MFS80 designs). The flux through the port plane splits exactly, with no cross term, as
P_x = P_g + B(F - a m, F - a m) (a = B(F, m) / B(m, m)): a backward wave and the evanescent field carry no forward
power of their own, and P_x is part of P_box, so P_g <= P_x <= P_box whenever the remainder carries outward power.
Radiation crossing the plane does enter P_g, through its overlap with m on the finite window (P_g / P_g(far) = 1.0005
2 um from the source of the uniform guide; P_g varies by 1.7e-3 along the seed's feeder), but only as part of P_x.
An evaluation with P_g > P_x or P_x > P_box is invalid (``beta_over_1``). Nothing is fitted to a design's beta.
The forms and the box flux integrate on the true wall positions (``wall_quad``, set with score_dft; ``face_weights``):
trapezoid weights in y and z, and the walls' mirror images in the curl. The earlier operator weighs row 0, which lies
on the y = 0 wall, as a full row, leaves out the half cell between col 0's strip and the z = 0 wall, and wraps the
differences onto the absorbers (together ~1e-3 in the port share). (An E-only overlap |<m|E>|^2 is not
power-orthogonal: radiation enters it linearly, by interference, and moved it by up to 0.4 % along a 32/15 feeder; it is
still reported, as ``beta_overlap_E``.)
Why: at Q ~2000 the ring-down beta depends on its gate (a co-excited, faster-decaying mode ripples U(t); at Q ~1e4 it
does not), so a step the proxies call downhill can score uphill. The DFT bins (~300 GHz wide) fit one pole with the
ring-down kappa there, 2.9 % background at the resonance bin.

With the ring-down's linewidth available (every iteration of a run) g^2 and the decay-rate proxies are evaluated on
the single frequency bin at the ring-down resonance (w_k = 1 at k_res). The earlier runs did the same: their
Lorentzian "pole filter" had a units error that made it 1e12 times too narrow (its width fell to the 1e-6 floor),
so the neighbouring bins carried weights ~9e-6 and the frequency regulariser L_freq had no gradient. L_freq is
therefore removed; only the driver's conformal re-pin keeps the resonance on D2.

Field registration. The phasor detector co-locates the components at the E_z Yee point. On this quarter grid (cell
centres xg, yg, zg; the y = 0 electric and z = 0 magnetic walls at the lower y and z edges; in the solver's frame the
magnetic wall lies half a cell below the first E_x/E_y node) sample (i, j, k) sits at (xg - dx/2, yg - dy/2,
zg + dz/2): row 0 lies on the y = 0 plane, col 0 one cell above the z = 0 plane. The v6 path uses these
true positions (``true_coords``); the earlier (v5) path labelled the samples with the cell centres.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch

from .constants import C0_UM, DIPOLE_MOMENT_CYCLING, EPS0_SI, F_D2, GAMMA_RB, HBAR
from .modes import curl_H_from_E


class CavityQED:
    """Cavity-QED reduction of the field and the pair-rate loss.

    Args:
        grid: Simulation grid (quarter domain).
        npml (int): Absorber thickness, cells (the energy and flux box stops npml + 2 cells from each absorbing face).
        freqs_sim (list[float]), k_res (int): Frequency grid (1/um) and the index of its centre bin.
        m_out (torch.Tensor), ix_out (int): Output-port mode (3, Ny, Nz) and its plane index.
        box_idx (tuple), cix (tuple): Atom-box slices (x0, x1, y0, y1, z0, z1) and the box index of the trap centre.
        sym_factor (float): Full-device energy factor (4 for the quarter domain). sym_axes: mirror axes.
        f_d2_sim (float): Target resonance for the detuning regulariser, 1/um.
        knee_GHz_freq, w_freq (float): unused (the former detuning regulariser).
        antinode_center_um, antinode_search_um (float): Window searched for the strongest sigma+ antinode.
    """

    def __init__(self, grid, npml, freqs_sim, k_res, m_out, ix_out, box_idx, cix, sym_factor=4.0, sym_axes=(1, 2),
                 f_d2_sim=F_D2, knee_GHz_freq=250.0, w_freq=0.3, antinode_center_um=0.0, antinode_search_um=1.5,
                 device='cuda', dtype=torch.float32):
        self.g = grid
        self.dev, self.dtype = device, dtype
        self.cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        self.set_freqs(freqs_sim, k_res)
        self.m_out = m_out
        self.mden = (m_out.abs() ** 2).sum()
        self.ix_out = int(ix_out)
        self.box, self.cix = box_idx, cix
        self.sym_factor = float(sym_factor)
        self.pref = float(DIPOLE_MOMENT_CYCLING) ** 2 / (2.0 * HBAR * EPS0_SI)      # g^2 prefactor
        # Energy / flux box: a mirror axis has no absorber on its min face
        b = npml + 2
        N = (grid.Nx, grid.Ny, grid.Nz)
        lo = [0 if a in sym_axes else b for a in range(3)]
        self.fi = (lo[0], N[0] - b, lo[1], N[1] - b, lo[2], N[2] - b)
        self.is_sym = tuple(a in sym_axes for a in range(3))
        self.dV = grid.dx * grid.dy * grid.dz
        self.f_d2_sim = float(f_d2_sim)
        self.w_freq = float(w_freq)
        self.knee_freq_sim = (float(knee_GHz_freq) * 1e9) / C0_UM
        self.anti_center = float(antinode_center_um)
        self.anti_hw = float(antinode_search_um)
        # set by the problem / driver
        self.v5_objective = None          # ObjectiveV5
        self.v5_center = None             # (trap x, trap z), um
        self.v5_sigma_um = None           # simulated cloud widths (3,), um
        self.v5_center_shift_um = None    # trap-centre shift from the nominal height (3,), um
        self.pole_filter = True
        self.stash_v5 = False             # keep the exact objective inputs for offline re-scoring
        self._v5_inputs = None
        self.v6_objective = None          # ObjectiveV6; when set it replaces v5
        self.v6_cloud = None              # (pos (n, 3) um, w (n,)) Boltzmann samples in the true-coordinate frame
        self.proxies_only = False         # skip the rate objective (unit-scale calibration call: kappa is in raw units)
        self.true_coords = False          # true Yee positions of the field samples (set with v6)
        self.diag_port = False            # keep per-bin port amplitudes (port_diag) in _diag
        self.stash_gsig = False           # with stash_v5: also keep the complex sigma+ coupling on the box
        self.score_dft = False            # beta and kappa from the resonance-bin proxies (see the module notes)
        self.port_mode = None             # score_dft: forward feeder mode on the port plane (set_port_mode)
        self.wall_quad = False            # flux operators' mirror-wall quadrature (face_weights; set with score_dft)
        self._diag = None

    def set_freqs(self, freqs_sim, k_res):
        self.Nf = len(freqs_sim)
        self.freqs = torch.as_tensor(np.asarray(freqs_sim), dtype=self.dtype, device=self.dev)
        self.omega_k = 2.0 * np.pi * self.freqs * C0_UM                           # rad/s
        self.k_res = int(k_res)

    def normalize(self, X, S_k):
        S = torch.as_tensor(np.asarray(S_k), dtype=self.cdtype, device=self.dev)
        return X / (S.reshape(self.Nf, 1, 1, 1, 1) + 1e-30)

    def set_port_mode(self, pm):
        """The forward feeder mode of ``betacheck.dft_port_factor`` (port_mode.pt) on this grid's port-plane window."""
        _, _, j0, j1, k0, k1 = self.fi
        if tuple(pm['window']) != (j0, j1, k0, k1) or tuple(pm['shape']) != (self.g.Ny, self.g.Nz) or not np.allclose(
                pm['d_um'], (float(self.g.dx), float(self.g.dy), float(self.g.dz)), rtol=1e-6, atol=0):
            raise ValueError(f'port mode of window {pm["window"]}, cross-section {pm["shape"]}, cells {pm["d_um"]}: '
                             f'this grid has {(j0, j1, k0, k1)}, {(self.g.Ny, self.g.Nz)}')
        if bool(pm.get('wall_quad', False)) != self.wall_quad:
            raise ValueError(f'port mode measured with wall_quad={bool(pm.get("wall_quad", False))}; this operator has '
                             f'wall_quad={self.wall_quad} (re-measure it with --wg_calib)')
        dev = self.dev
        self.port_mode = {'freqs': np.asarray(pm['freqs_sim'], dtype=float),
                          'E': [torch.as_tensor(e, dtype=torch.complex128, device=dev) for e in pm['E']],
                          'H': [torch.as_tensor(h, dtype=torch.complex128, device=dev) for h in pm['H']],
                          'P': [float(v) for v in pm['P']], 'c': pm.get('c')}

    def face_weights(self):
        """(w_y over j0:j1, w_z over k0:k1), float64: the flux operators' transverse quadrature weights.

        Without ``wall_quad`` all 1 (the earlier operator). With it, the trapezoid at the true wall positions (the
        flux density is even across both walls): row 0 lies on the y = 0 electric wall (weight 1/2); the z = 0
        magnetic wall lies one cell below col 0, its value from the even quartic through cols 0-2,
        (15 f0 - 6 f1 + f2) / 10, so cols 0-2 weigh 1 + 3/4, 1 - 3/10 and 1 + 1/20."""
        _, _, j0, j1, k0, k1 = self.fi
        wy = torch.ones(j1 - j0, dtype=torch.float64, device=self.dev)
        wz = torch.ones(k1 - k0, dtype=torch.float64, device=self.dev)
        if self.wall_quad:
            if not (self.is_sym[1] and self.is_sym[2] and j0 == 0 and k0 == 0):
                raise ValueError('wall_quad needs the quarter domain (mirror walls on the low y and z faces)')
            wy[0] = 0.5
            wz[0], wz[1], wz[2] = 1.75, 0.7, 1.05
        return wy, wz

    def port_mode_bin(self, k):
        """(the port mode's nearest bin to bin k, its offset in GHz); warns once past 100 GHz (P_g ~ -2e-7 / GHz)."""
        f = self.port_mode['freqs']
        q = int(np.argmin(np.abs(f - float(self.freqs[k]))))
        df = float((f[q] - float(self.freqs[k])) * C0_UM / 1e9)
        if abs(df) > 100.0 and not self.port_mode.get('far_warned'):
            self.port_mode['far_warned'] = True
            warnings.warn(f'port mode: the nearest bin is {df:+.0f} GHz from the scored bin')
        return q, df

    def port_power(self, E, k=None, plane=0):
        """(P_g, P_x) at bin k (default the resonance bin) on the plane ``plane`` cells into the feeder from the port
        plane, float64 box-flux units: the forward guided power (power-orthogonal projection on ``port_mode``, see the
        module notes) and the net outward flux -sum S_x dA. P_g carries the gradient."""
        k = self.k_res if k is None else int(k)
        i0 = self.fi[0] + int(plane)
        _, _, j0, j1, k0, k1 = self.fi
        pm = self.port_mode
        q, _ = self.port_mode_bin(k)
        Ek = E[k, :, i0 - 1:i0 + 2].to(torch.complex128)
        H = curl_H_from_E(Ek, float(self.g.dx), float(self.g.dy), float(self.g.dz), 2.0 * np.pi * float(self.freqs[k]),
                          walls=self.wall_quad)
        Fy, Fz = Ek[1, 1, j0:j1, k0:k1], Ek[2, 1, j0:j1, k0:k1]
        Gy, Gz = H[1, 1, j0:j1, k0:k1], H[2, 1, j0:j1, k0:k1]
        (my, mz), (hy, hz) = pm['E'][q], pm['H'][q]
        wy, wz = self.face_weights()
        W = wy[:, None] * wz[None, :] * (float(self.g.dy) * float(self.g.dz))
        # B(F, m) and B(F, F) with (A x B) . n = -(A_y B_z - A_z B_y)
        b_fm = -0.25 * (W * ((Fy * hz.conj() - Fz * hy.conj()) + (my.conj() * Gz - mz.conj() * Gy))).sum()
        P_x = -0.5 * (W * (Fy * Gz.conj() - Fz * Gy.conj()).real).sum()
        return b_fm.abs() ** 2 / pm['P'][q], P_x.detach()

    def guided_power(self, E):
        """|<m_out|E_k>|^2 / |m_out|^4 at the output plane, (Nf,)."""
        sl = E[:, :, self.ix_out, :, :]
        a = (self.m_out.conj().unsqueeze(0) * sl).sum(dim=(1, 2, 3)) / (self.mden + 1e-30)
        return a.abs() ** 2

    def port_diag(self, E, U_decay, planes=(0, 2, 4, 8, 16)):
        """Per-bin data for the waveguide-proxy study (no effect on the loss): at the output plane and at planes
        further into the feeder, the mode amplitude with all three components of the mode (``guided_power``) and with
        the transverse ones only (the ring-down's projection); U_decay and the outward box flux per bin."""
        with torch.no_grad():
            m = self.m_out
            ntr = (m[1].abs() ** 2 + m[2].abs() ** 2).sum()
            out = {'freqs': self.freqs.double().cpu(), 'k_res': self.k_res, 'U_decay': U_decay.double().cpu()}
            for j in planes:
                sl = E[:, :, self.ix_out + j, :, :]
                out[f'a_all_{j}'] = ((m.conj().unsqueeze(0) * sl).sum(dim=(1, 2, 3)) / self.mden).cpu()
                out[f'a_tr_{j}'] = (((m[1].conj() * sl[:, 1]).sum(dim=(1, 2)) + (m[2].conj() * sl[:, 2]).sum(dim=(1, 2)))
                                    / ntr).cpu()
            out['P_box'] = torch.stack([self.kappa_tot_raw(E, torch.eye(self.Nf, device=E.device)[k], U_decay)
                                        * U_decay[k] for k in range(self.Nf)]).cpu()
            if self.port_mode is not None:          # forward guided power and net flux along the feeder, resonance bin
                pl = (0, 1, 2, 3, 4, 6, 8, 12, 16)
                pp = [self.port_power(E, plane=j) for j in pl]
                out['feeder_planes'] = list(pl)
                out['feeder_P_g'] = [float(a) for a, _ in pp]
                out['feeder_P_x'] = [float(b) for _, b in pp]
        return out

    def kappa_tot_raw(self, E, w, U_decay):
        """sum_k w_k P_out,k / U_k, with P_out the outward time-averaged Poynting flux through the faces of the energy
        box that are not mirror planes (float64), with the transverse weights of ``face_weights``. Bins with weight
        below 1e-4 are skipped."""
        i0, i1, j0, j1, k0, k1 = self.fi
        dx, dy, dz = self.g.dx, self.g.dy, self.g.dz
        dAx, dAy, dAz = dy * dz, dx * dz, dx * dy
        if self.wall_quad:
            wy, wz = self.face_weights()
            wyz = wy[:, None] * wz[None, :]
        active = [k for k in range(self.Nf) if float(w[k]) > 1e-4]
        if self.k_res not in active:
            active.append(self.k_res)
        num = torch.zeros((), dtype=torch.float64, device=E.device)
        for k in active:
            omega = 2.0 * np.pi * float(self.freqs[k])
            H = curl_H_from_E(E[k], dx, dy, dz, omega, walls=self.wall_quad)
            Sx = 0.5 * (E[k, 1] * H[2].conj() - E[k, 2] * H[1].conj()).real
            Sy = 0.5 * (E[k, 2] * H[0].conj() - E[k, 0] * H[2].conj()).real
            Sz = 0.5 * (E[k, 0] * H[1].conj() - E[k, 1] * H[0].conj()).real
            if self.wall_quad:                  # (the mirror faces carry no flux; x has no mirror)
                P = ((Sx[i1 - 1, j0:j1, k0:k1] * wyz).sum() * dAx
                     - (Sx[i0, j0:j1, k0:k1] * wyz).sum() * dAx
                     + (Sy[i0:i1, j1 - 1, k0:k1] * wz[None, :]).sum() * dAy
                     + (Sz[i0:i1, j0:j1, k1 - 1] * wy[None, :]).sum() * dAz)
                num = num + w[k].double() * P.double() / (U_decay[k] + 1e-300)
                continue
            P = (Sx[i1 - 1, j0:j1, k0:k1].sum() * dAx
                 + Sy[i0:i1, j1 - 1, k0:k1].sum() * dAy
                 + Sz[i0:i1, j0:j1, k1 - 1].sum() * dAz)
            if not self.is_sym[0]:
                P = P - Sx[i0, j0:j1, k0:k1].sum() * dAx
            if not self.is_sym[1]:
                P = P - Sy[i0:i1, j0, k0:k1].sum() * dAy
            if not self.is_sym[2]:
                P = P - Sz[i0:i1, j0:j1, k0].sum() * dAz
            num = num + w[k].double() * P.double() / (U_decay[k] + 1e-300)
        return num

    def __call__(self, X, S_k, eps_real, kappa_wg_scale=1.0, kappa_tot_scale=1.0, beta_truth=None,
                 kappa_tot_truth_radps=None):
        """(loss, aux). With ``beta_truth`` and ``kappa_tot_truth_radps`` (the ring-down at this geometry) the scales
        are s = truth / proxy, so beta and kappa take the ring-down values; otherwise the given fixed scales apply.
        With ``score_dft``: s_wg = s_tot = kappa_tot_scale and kappa_wg from the forward guided power ``port_power``
        (the ring-down values are only reported, as beta_rd and the *_scale_rd).

        loss = L_rate (L_freq, the former frequency regulariser, is identically 0; see the module notes).
        """
        eps = 1e-30
        E = self.normalize(X, S_k)                                                 # (Nf, 3, Nx, Ny, Nz)
        i0, i1, j0, j1, k0, k1 = self.fi
        Ephys = E[:, :, i0:i1, j0:j1, k0:k1]
        eps_phys = eps_real[i0:i1, j0:j1, k0:k1]
        u_energy = eps_phys.unsqueeze(0) * (Ephys.abs() ** 2).sum(dim=1)
        U_g = self.sym_factor * u_energy.sum(dim=(1, 2, 3)) * self.dV              # (Nf,) um^3
        U_g_m3 = U_g * 1e-18

        # Bin weights: the single bin at the ring-down resonance when the ring-down is available, else the energy
        # weights (fallback after a failed ring-down)
        w = U_g / (U_g.sum() + eps)
        offpole = None
        if self.pole_filter and (kappa_tot_truth_radps is not None or self.score_dft):
            w = torch.zeros_like(U_g)
            w[self.k_res] = 1.0
            if self.Nf > 1:
                d_k = self.freqs - self.freqs[self.k_res]
                bin_w = float(self.freqs[1] - self.freqs[0])
                offpole = float(((U_g * (d_k.abs() > 1.5 * bin_w)).sum() / (U_g.sum() + eps)).detach())
        f_hat = (w * self.freqs).sum()                                             # 1/um

        P_wg = self.guided_power(E)
        edge_bin = int(torch.argmax(U_g).item()) in (0, self.Nf - 1)

        L_freq = torch.zeros((), dtype=U_g.dtype, device=U_g.device)              # removed (see the module notes)

        # sigma+ (Delta m = +1) couples to (E_x - i E_y)/sqrt(2) under the e^{-i w t} phasor convention
        xb0, xb1, yb0, yb1, zb0, zb1 = self.box
        Exb = E[:, 0, xb0:xb1, yb0:yb1, zb0:zb1]
        Eyb = E[:, 1, xb0:xb1, yb0:yb1, zb0:zb1]
        u_pol = 0.5 * (Exb - 1j * Eyb).abs() ** 2

        wk = w.reshape(self.Nf, 1, 1, 1)
        wom = (self.omega_k / (U_g_m3 + eps)).reshape(self.Nf, 1, 1, 1)
        g2 = self.pref * (wk * wom * u_pol).sum(dim=0)                             # (bx, by, bz) rad^2/s^2
        g_rad = torch.sqrt(g2 + eps)

        # Decay-rate proxies in float64 (U_decay ~ 1e-21: d(P/U)/dU overflows float32)
        U_decay = 0.5 * EPS0_SI * U_g_m3.double()
        wg_raw = (w.double() * P_wg.double() / (U_decay + eps)).sum()
        kt_raw = self.kappa_tot_raw(E, w, U_decay)
        if self.score_dft:
            if self.port_mode is None:
                raise ValueError('score_dft needs port_mode (betacheck.dft_port_factor, --wg_calib)')
            if not self.pole_filter:
                raise ValueError('score_dft scores the resonance bin alone: it needs the pole filter')
            P_g, P_x = self.port_power(E)
            pm_df = self.port_mode_bin(self.k_res)[1]
            P_box = float(kt_raw.detach()) * float(U_decay[self.k_res])
            wg_E = float(P_wg[self.k_res]) * self.port_mode['c'] if self.port_mode.get('c') else None
            wg_raw = P_g / (U_decay[self.k_res] + eps)
        if self.diag_port:
            self._diag = self.port_diag(E, U_decay)

        have_rd = (beta_truth is not None) and (kappa_tot_truth_radps is not None)
        bt = s_wg_rd = s_tot_rd = None
        if have_rd:
            ktt = float(kappa_tot_truth_radps)
            bt = float(min(beta_truth, 1.0))
            s_tot_rd = ktt / (float(kt_raw.detach()) + eps)
            s_wg_rd = (bt * ktt) / (float(wg_raw.detach()) + eps)
        self_cal = have_rd and not self.score_dft
        if self_cal:
            s_wg, s_tot = s_wg_rd, s_tot_rd
        elif self.score_dft:
            s_wg = s_tot = float(kappa_tot_scale)
        else:
            s_wg, s_tot = float(kappa_wg_scale), float(kappa_tot_scale)
        kappa_wg = (s_wg * wg_raw).to(g2.dtype)
        kappa_tot = torch.maximum((s_tot * kt_raw).to(g2.dtype), kappa_wg)
        beta = torch.clamp(kappa_wg / kappa_tot, 0.0, 1.0)
        C = 4.0 * g2 / (kappa_tot * GAMMA_RB)                                      # (bx, by, bz)

        if self.proxies_only:
            L_v5, v5_aux = torch.zeros((), dtype=g2.dtype, device=g2.device), {}
        elif self.v6_objective is not None:
            # Pair rate over the Boltzmann cloud; the box axes are the samples' true positions (absolute frame)
            coords = self.sample_axes(self.box)
            pos, wc = self.v6_cloud
            L_v5, R_v5, v5_aux = self.v6_objective(C, coords, beta, kappa_tot, pos, wc)
            if self.stash_v5:
                self._v5_inputs = {
                    'C': C.detach().double().cpu(), 'coords': [c.detach().cpu() for c in coords],
                    'beta': float(beta), 'kappa': float(kappa_tot), 'objective': 'v6',
                    'pos': pos.detach().double().cpu(), 'w': wc.detach().double().cpu()}
                if self.stash_gsig:
                    # the complex sigma+ coupling (rad/s) on the box at the dominant bin, |g_sig|^2 = g2 for a one-hot
                    # w, and the three field components there in the same units (phase-sensitive post-processing)
                    kb = int(torch.argmax(w).item())
                    amp = torch.sqrt(self.pref * wom[kb, 0, 0, 0])
                    self._v5_inputs['g_sig'] = (amp * (Exb[kb] - 1j * Eyb[kb]) / np.sqrt(2.0)).detach().cpu().to(
                        torch.complex128)
                    self._v5_inputs['E_box'] = (amp * E[kb, :, xb0:xb1, yb0:yb1, zb0:zb1]).detach().cpu().to(
                        torch.complex128)
        else:
            # Pair rate at the target visibility, over the thermal cloud (coordinates relative to the trap centre)
            cx, cz = self.v5_center
            coords = (self.g.xg[xb0:xb1].double() - cx, self.g.yg[yb0:yb1].double(), self.g.zg[zb0:zb1].double() - cz)
            L_v5, R_v5, v5_aux = self.v5_objective(C, coords, beta, kappa_tot, sigma_um=self.v5_sigma_um,
                                                   center_shift_um=self.v5_center_shift_um)
            if self.stash_v5:
                _cs, _sg = self.v5_center_shift_um, self.v5_sigma_um
                self._v5_inputs = {
                    'C': C.detach().double().cpu(), 'coords': [c.detach().cpu() for c in coords],
                    'beta': float(beta), 'kappa': float(kappa_tot),
                    'sigma_um': None if _sg is None else torch.as_tensor(_sg).detach().double().cpu(),
                    'center_shift_um': None if _cs is None else torch.as_tensor(_cs).detach().double().cpu()}
        L_phys = L_v5.to(g2.dtype)
        loss = L_phys + L_freq

        cc = self.cix
        g_c = float(g_rad[cc]); C_c = float(C[cc])
        anti_ix, anti_x = self.locate_antinode(E.detach(), w.detach())
        aux = {
            'L_phys': float(L_phys), 'L_freq': float(L_freq),
            'beta': float(beta),
            'kappa_wg_2pi_GHz': float(kappa_wg) / (2 * np.pi) / 1e9,
            'kappa_tot_2pi_GHz': float(kappa_tot) / (2 * np.pi) / 1e9,
            'kappa_tot_raw': float(kt_raw),
            'Q': float(2 * np.pi * self.f_d2_sim * C0_UM / (float(kappa_tot) + 1e-300)),
            'g_center_2pi_GHz': g_c / (2 * np.pi) / 1e9, 'C_center': C_c,
            'f_hat_sim': float(f_hat),
            'detuning_GHz': float((f_hat - self.f_d2_sim) * C0_UM / 1e9),
            'edge_bin': bool(edge_bin), 'argmax_bin': int(torch.argmax(U_g).item()),
            'U_g_min': float(U_g.min()), 'U_g_max': float(U_g.max()),
            'weights': [float(v) for v in w.detach().cpu()],
            'offpole_energy': offpole,
            'self_cal': bool(self_cal),
            'kappa_wg_scale_eff': float(s_wg), 'kappa_tot_scale_eff': float(s_tot),
            'score_dft': bool(self.score_dft), 'beta_rd': bt,
            'beta_raw': float(s_wg * wg_raw) / (float(s_tot * kt_raw) + 1e-300),
            'beta_over_1': bool(self.score_dft and (float(P_g) > float(P_x) or float(P_x) > P_box)),
            'beta_port_flux': float(P_x) / (P_box + 1e-300) if self.score_dft else None,
            'beta_overlap_E': wg_E / (P_box + 1e-300) if self.score_dft and wg_E is not None else None,
            'port_mode_df_GHz': pm_df if self.score_dft else None,
            'kappa_rd_2pi_GHz': float(kappa_tot_truth_radps) / (2 * np.pi) / 1e9 if have_rd else None,
            'kappa_wg_scale_rd': s_wg_rd, 'kappa_tot_scale_rd': s_tot_rd,
            'antinode_ix': int(anti_ix), 'antinode_x_um': float(anti_x),
            'antinode_cell_x_um': float(self.g.xg[anti_ix]),          # centre of the antinode sample's cell
            'fourg_over_kappa': 4.0 * g_c / (float(kappa_tot) + 1e-30),
        }
        aux.update(v5_aux)
        return loss, aux

    def sample_axes(self, box):
        """True positions (X, Y, Z) of the co-located field samples of a box (x0, x1, y0, y1, z0, z1), float64 um."""
        xb0, xb1, yb0, yb1, zb0, zb1 = box
        g = self.g
        return (g.xg[xb0:xb1].double() - 0.5 * g.dx, g.yg[yb0:yb1].double() - 0.5 * g.dy,
                g.zg[zb0:zb1].double() + 0.5 * g.dz)

    def locate_antinode(self, E, w):
        """(x index, x) of the strongest sigma+ lobe along the beam at the trap height on the y = 0 plane, within
        the search window. x is the sample's true position with ``true_coords`` (the cell centre otherwise, as in
        the earlier runs); the driver re-centres the atom box and the tweezer on the sample's cell centre
        (``antinode_cell_x_um``), so the beam sits on a cell centre without ties between two cells."""
        xb0, xb1, yb0, yb1, zb0, zb1 = self.box
        iy = yb0 + int(self.cix[1])
        iz = zb0 + int(self.cix[2])
        Exl = E[:, 0, :, iy, iz]
        Eyl = E[:, 1, :, iy, iz]
        u_line = (w.reshape(-1, 1) * 0.5 * (Exl - 1j * Eyl).abs() ** 2).sum(dim=0)
        xg = self.g.xg
        mask = (xg - self.anti_center).abs() <= self.anti_hw
        u_masked = torch.where(mask, u_line.to(xg.dtype), torch.full_like(u_line.to(xg.dtype), -1.0))
        ix = int(torch.argmax(u_masked).item())
        return ix, float(xg[ix]) - (0.5 * self.g.dx if self.true_coords else 0.0)
