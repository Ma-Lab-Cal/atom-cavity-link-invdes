"""Forward-only FDTD ring-down: resonance, loaded Q, total linewidth kappa and waveguide fraction beta.

A point dipole at the defect is driven by a short pulse at the current resonance estimate. The decaying field is
recorded at the output port (projected on the guided mode), at a few point probes along the beam, and as total-energy
snapshots. A matrix-pencil (Hua-Sarkar) fit of the port trace gives the cavity pole, hence f_res, Q and
kappa = omega/Q; the waveguide decay rate kappa_wg is the guided power through the port divided by the cavity energy.
The run uses the same walls, permittivity and solver as the differentiable forward pass (``fields.py``), so the
resonance it reports is the one the objective's frequency grid is centred on.

Units: sim units (c = 1): time in um/c, frequency in 1/um. A pole s has f = Im(s)/2pi, kappa = -2 Re(s),
Q = Im(s)/(-2 Re(s)).

Collocation. The output-port mode is defined with x on the grid nodes and y, z at cell centres. The detectors record
raw Yee components and the port field is moved onto that anchor by half-cell forward averages (E_y along z, E_z along
y).
"""
from __future__ import annotations

import time

import numpy as np

from .constants import C0_UM, F_D2_HZ


# ── matrix-pencil damped-exponential estimator ───────────────────────────────────────────────────────────────────
def matrix_pencil(y, dt, order=None, L=None, sv_tol=1e-3, order_cap=24, L_cap=600):
    """Fit y[n] ~= sum_l A_l z_l^n (z_l = exp(s_l dt)) by the matrix pencil.

    The model order is the number of singular values above ``sv_tol`` times the largest (capped at ``order_cap``);
    the pencil parameter L is capped at ``L_cap`` so the Hankel SVD stays tractable. Returns a dict with the poles
    ``s`` (1/time), amplitudes ``A`` and the relative ``residual`` ||y - fit|| / ||y||.
    """
    y = np.asarray(y).astype(complex)
    N = y.shape[0]
    if N < 8:
        return dict(s=np.array([], complex), A=np.array([], complex), residual=1.0)
    if L is None:
        L = min(N // 3, L_cap)
    L = int(np.clip(L, 3, N - 3))
    Nr = N - L
    idx = np.arange(Nr)[:, None] + np.arange(L + 1)[None, :]       # Hankel (Nr, L+1): Y[i, j] = y[i + j]
    Y = y[idx]
    U, sv, Vh = np.linalg.svd(Y, full_matrices=False)
    if order is None:
        M = int(np.sum(sv > sv_tol * sv[0]))
        M = int(np.clip(M, 1, min(L, order_cap)))
    else:
        M = int(np.clip(order, 1, min(L, order_cap)))
    V = Vh.conj().T[:, :M]                                           # dominant right subspace
    V1 = V[:-1, :]; V2 = V[1:, :]
    z = np.linalg.eigvals(np.linalg.pinv(V1) @ V2)
    z = z[np.abs(z) > 1e-12]
    s = np.log(z) / dt
    n = np.arange(N)
    Zmat = z[None, :] ** n[:, None]                                  # amplitudes: least squares on the Vandermonde
    A, *_ = np.linalg.lstsq(Zmat, y, rcond=None)
    fit = Zmat @ A
    res = float(np.linalg.norm(y - fit) / (np.linalg.norm(y) + 1e-30))
    return dict(s=s, A=A, residual=res, order=M, z=z)


def poles_to_modes(s, A=None):
    """Decaying, positive-frequency poles as dicts of f_sim, kappa_sim, Q and |A|."""
    s = np.asarray(s)
    f = s.imag / (2 * np.pi)
    kap = -2.0 * s.real                                              # amplitude decay -> energy kappa
    keep = (kap > 0) & (f > 0)
    out = []
    for i in np.where(keep)[0]:
        Q = float(f[i] * 2 * np.pi / kap[i]) if kap[i] > 0 else np.inf
        amp = float(abs(A[i])) if A is not None and i < len(A) else 1.0
        out.append(dict(f_sim=float(f[i]), kappa_sim=float(kap[i]), Q=Q, amp=amp))
    return out


def select_physical_pole(traces, t, t_off, f_target_sim, df_window_frac=0.10, sv_tol=1e-3, max_samples=4000,
                         L_cap=500, nyq_frac=0.2, band_frac=0.05):
    """Cross-probe consensus pole from point-probe traces (Nt, n_probes) after ``t_off``.

    Each trace is decimated to about ``max_samples`` (keeping more than 1/nyq_frac samples per period), fitted, and
    reduced to its highest-Q in-band pole above an amplitude floor; the consensus frequency is the amplitude-weighted
    median and Q the median. Used as a cross-check on, and fallback for, the mode-port fit.
    """
    t = np.asarray(t, float)
    dt = float(t[1] - t[0])
    i_lo = int(np.searchsorted(t, t_off))
    N = len(t)
    navail = N - i_lo
    stride = max(1, navail // int(max_samples))
    while stride > 1 and (dt * stride) * f_target_sim > nyq_frac:
        stride -= 1
    dt_eff = dt * stride
    per_probe = []
    residuals = []
    for p in range(traces.shape[1]):
        y = np.real(traces[i_lo::stride, p]).astype(float)
        if y.shape[0] < 32 or np.max(np.abs(y)) < 1e-14:
            continue
        y = y - np.mean(y)
        mp = matrix_pencil(y, dt_eff, sv_tol=sv_tol, L_cap=L_cap)
        modes = poles_to_modes(mp['s'], mp['A'])
        if not modes:
            continue
        residuals.append(mp['residual'])
        in_band = [m for m in modes if abs(abs(m['f_sim']) - f_target_sim) < band_frac * f_target_sim]
        if not in_band:
            continue
        amax = max(m['amp'] for m in in_band)
        hiq = [m for m in in_band if m['amp'] >= 0.12 * amax and 300.0 <= m['Q'] <= 1e7]
        best = max(hiq or in_band, key=lambda m: (m['Q'], m['amp']))
        half = i_lo + (N - i_lo) // 2                                # window stability: refit the second half
        y2 = np.real(traces[half::stride, p]).astype(float)
        Q2 = None
        if y2.shape[0] >= 32 and np.max(np.abs(y2)) > 1e-14:
            m2 = poles_to_modes(matrix_pencil(y2 - y2.mean(), dt_eff, sv_tol=sv_tol, L_cap=L_cap)['s'])
            if m2:
                m2.sort(key=lambda m: abs(m['f_sim'] - f_target_sim))
                Q2 = m2[0]['Q']
        per_probe.append(dict(f_sim=best['f_sim'], Q=best['Q'], amp=best['amp'], Q_halfwin=Q2))
    if not per_probe:
        return dict(ok=False, reason='no physical pole found')
    fs = np.array([m['f_sim'] for m in per_probe])
    Qs = np.array([m['Q'] for m in per_probe])
    ws = np.array([m['amp'] for m in per_probe]); ws = ws / (ws.sum() + 1e-30)
    order = np.argsort(fs)
    f_res_sim = float(np.interp(0.5, np.cumsum(ws[order]), fs[order]))
    Q_med = float(np.median(Qs))
    f_res_Hz = f_res_sim * C0_UM
    kappa_tot = 2 * np.pi * f_res_Hz / Q_med if Q_med > 0 else np.nan
    f_spread_GHz = float((fs.max() - fs.min()) * C0_UM / 1e9)
    Qhw = np.array([m['Q_halfwin'] for m in per_probe if m['Q_halfwin']], float)
    Q_winvar = float(np.nanstd(Qhw) / (np.nanmean(Qhw) + 1e-30)) if Qhw.size else np.nan
    return dict(ok=True, f_res_sim=f_res_sim, f_res_THz=f_res_Hz / 1e12, Q=Q_med,
                kappa_tot_2pi_GHz=float(kappa_tot / (2 * np.pi) / 1e9), n_probes=len(per_probe),
                quality=dict(f_res_spread_GHz=f_spread_GHz, Q_window_relvar=Q_winvar,
                             residual_median=float(np.median(residuals)),
                             detuning_GHz=float((f_res_Hz - F_D2_HZ) / 1e9)))


def build_mode_port(prob):
    """Output-mode projection at the guide plane ``prob.ix_out``: a_out(t) = <conj(e_t), E_t> / sum |e_t|^2.

    The projection is cavity-mode selective (it rejects off-mode slab and substrate poles). For a guided mode
    e^{i beta x}, H_z ~= neff E_y and H_y ~= -neff E_z, so the forward power is P = 1/2 |neff| integral(|E_y|^2 +
    |E_z|^2) dA in the simulation field, and the mode normalisation cancels. Returns (port, meta) with
    meta = {neff, norm, dA}.
    """
    import torch
    m = prob.m_out                                                   # (3, Ny, Nz) complex, quarter plane
    norm = float((m[1].abs() ** 2 + m[2].abs() ** 2).sum().item())
    proj = torch.zeros_like(m)
    proj[1] = m[1].conj() / (norm + 1e-30)
    proj[2] = m[2].conj() / (norm + 1e-30)
    dA = float(prob.grid.dx) * float(prob.grid.dz)                   # dy = dx
    port = {'axis': 0, 'index': int(prob.ix_out), 'proj': proj}
    return port, dict(neff=abs(float(getattr(prob, 'mode_neff', 1.0))), norm=norm, dA=dA)


def _pick_pole(f, kap, A, f_target, band_frac, select='hiq', amp_floor=0.12, q_range=(300.0, 1e7)):
    """Index of the physical cavity pole in (f, kap, A), or None.

    Among in-band decaying poles with |A| >= amp_floor max|A| and Q in q_range, take the highest Q (ties toward
    larger |A|): when several modes are co-excited the design's fundamental is the high-Q one, and max-|A| alone can
    lock onto a stronger, lower-Q neighbour. select='amp' takes the largest in-band |A|.
    """
    dec = np.where(kap > 0)[0]
    if dec.size == 0:
        return None
    band = [i for i in dec if abs(abs(f[i]) - f_target) < band_frac * f_target]
    if not band:
        band = [min(dec, key=lambda i: abs(abs(f[i]) - f_target))]
    if select == 'amp':
        return max(band, key=lambda i: abs(A[i]))
    Amax = max(abs(A[i]) for i in band)
    Qof = lambda i: abs(f[i]) * 2 * np.pi / kap[i]
    cand = [i for i in band if abs(A[i]) >= amp_floor * Amax and q_range[0] <= Qof(i) <= q_range[1]]
    if not cand:
        return max(band, key=lambda i: abs(A[i]))
    return max(cand, key=lambda i: (Qof(i), abs(A[i])))


def fit_pole_trace(y, t, t_off, f_target, max_samples=4000, L_cap=500, nyq_frac=0.2, sv_tol=1e-3, band_frac=0.05,
                   select='hiq'):
    """Matrix-pencil fit of one complex trace after ``t_off``: the physical pole near ``f_target`` with its complex
    amplitude A_plus at ``t_off``.

    The search is limited to |f| within +-band_frac f_target: the bus carries strongly coupled, far-detuned low-Q
    features whose amplitude dwarfs the cavity's. a_out is a complex overlap of a real field, so the physical
    e^{-i w t} pole sits at negative pole frequency next to a weaker image at +|f|; f_res is reported as |f|. The fit
    is repeated on the second half of the window as a stability check (f_halfwin, Q_halfwin).
    """
    t = np.asarray(t, float); dt = float(t[1] - t[0])
    i_lo = int(np.searchsorted(t, t_off)); N = len(t)
    navail = N - i_lo
    stride = max(1, navail // int(max_samples))
    while stride > 1 and (dt * stride) * f_target > nyq_frac:
        stride -= 1
    dt_eff = dt * stride
    ys = np.asarray(y)[i_lo::stride]
    if ys.shape[0] < 32 or np.max(np.abs(ys)) < 1e-30:
        return dict(ok=False)
    ys = ys - ys.mean()
    mp = matrix_pencil(ys, dt_eff, sv_tol=sv_tol, L_cap=L_cap)
    s, A = mp['s'], mp['A']
    f = s.imag / (2 * np.pi); kap = -2.0 * s.real
    i0 = _pick_pole(f, kap, A, f_target, band_frac, select=select)
    if i0 is None:
        return dict(ok=False)
    f_res = abs(float(f[i0]))
    Q = float(f_res * 2 * np.pi / kap[i0]) if kap[i0] > 0 else np.inf
    half = i_lo + (N - i_lo) // 2
    y2 = np.asarray(y)[half::stride]; Qhw = None; fhw = None
    if y2.shape[0] >= 32 and np.max(np.abs(y2)) > 1e-30:
        mp2 = matrix_pencil(y2 - y2.mean(), dt_eff, sv_tol=sv_tol, L_cap=L_cap)
        f2 = mp2['s'].imag / (2 * np.pi); k2 = -2.0 * mp2['s'].real
        A2 = mp2['A']
        j = _pick_pole(f2, k2, A2, f_target, band_frac, select=select)
        if j is not None:
            fhw = abs(float(f2[j]))
            Qhw = float(fhw * 2 * np.pi / k2[j]) if k2[j] > 0 else None
    return dict(ok=True, f_res_sim=f_res, kappa_tot_sim=float(kap[i0]), A_plus=complex(A[i0]), t_A=float(t[i_lo]),
                residual=float(mp['residual']), Q=Q, Q_halfwin=Qhw, f_halfwin=fhw, stride=stride)


def analyze_ring_down(tr, t, Ut, ts, *, f_target, t_src_off, T_tot, nt, have_mode, npt, mode_meta, band_frac=0.05,
                      t_off_um=None, tag='ckpt', beta_gate_um=None, u_fit_t0_um=None):
    """(f_res, Q, kappa, kappa_wg, beta) from ring-down traces.

    Args:
        tr: port traces (Nt, n_ports), complex; column 0 is the mode port when ``have_mode``, the rest point probes.
        t: time axis (Nt,), um/c. Ut, ts: cavity-energy samples and their times.
        f_target: carrier the band is centred on, 1/um. t_src_off: time the source is off. T_tot: run duration.
        nt: number of steps (reported). npt: index of the first point probe in ``tr``.
        mode_meta: ``build_mode_port`` metadata, or None.
        band_frac: half-width of the in-band window as a fraction of f_target.
        t_off_um: explicit gate time; by default a ladder of gates is tried and the one whose port fit is in band with
            the smallest residual is kept (the ring-down is clean only after the far-detuned transients decay).
        beta_gate_um: fixed time at which beta is measured (port amplitude and energy referred to it), independent
            of the auto gate. u_fit_t0_um: start of the energy-fit window (default: the beta gate).
    """
    C = C0_UM / (2 * np.pi) / 1e9                                    # 1/um -> 2pi GHz
    if t_off_um is not None:
        t_off_cands = [float(t_off_um)]
    else:
        ladder = [t_src_off] + [fr * T_tot for fr in (0.08, 0.15, 0.25, 0.40)]
        t_off_cands = sorted({x for x in ladder if t_src_off <= x < 0.6 * T_tot})
    best = None
    if have_mode:
        for toff in t_off_cands:
            cand = fit_pole_trace(tr[:, 0], t, toff, f_target, band_frac=band_frac)
            if not cand.get('ok'):
                continue
            det = abs(cand['f_res_sim'] - f_target)
            score = cand['residual'] + (0.0 if det < band_frac * f_target else 10.0)
            if best is None or score < best[0]:
                best = (score, toff, cand)
    t_off = best[1] if best else t_off_cands[-1]
    mf = best[2] if best else dict(ok=False)

    em = (ts > t_off) & (Ut > Ut.max() * 1e-4) if ts.size else np.array([], bool)
    t_b, mf_b = t_off, mf                                            # beta's window: fixed if asked for, else the gate
    if beta_gate_um is not None and have_mode:
        cand = fit_pole_trace(tr[:, 0], t, float(beta_gate_um), f_target, band_frac=band_frac)
        if cand.get('ok') and abs(cand['f_res_sim'] - f_target) < band_frac * f_target:
            t_b, mf_b = float(beta_gate_um), cand
    t_u = t_b if u_fit_t0_um is None else float(u_fit_t0_um)
    em_u = (ts > t_u) & (Ut > Ut.max() * 1e-4) if ts.size else np.array([], bool)
    kap_e = None
    if em.sum() >= 4:                                                # energy log-slope (cross-check only)
        kap_e = float(-np.polyfit(ts[em], np.log(Ut[em]), 1)[0])

    pts = select_physical_pole(tr[:, npt:], t, t_off, f_target, band_frac=band_frac) \
        if tr.shape[1] > npt else dict(ok=False)

    if mf.get('ok'):
        f_res_sim = mf['f_res_sim']; kap_tot_sim = mf['kappa_tot_sim']
        residual = mf['residual']
        fhw = mf.get('f_halfwin'); Qhw = mf.get('Q_halfwin')
        f_stab_GHz = (abs(f_res_sim - fhw) * C0_UM / 1e9) if fhw else np.nan
        Q0 = float(f_res_sim * 2 * np.pi / kap_tot_sim) if kap_tot_sim > 0 else np.inf
        Q_winvar = (abs(Q0 - Qhw) / (abs(Q0) + 1e-30)) if Qhw else np.nan
        primary = 'mode'
    elif pts.get('ok'):
        f_res_sim = pts['f_res_sim']
        kap_tot_sim = pts['kappa_tot_2pi_GHz'] * 1e9 * 2 * np.pi / C0_UM
        residual = pts['quality']['residual_median']
        f_stab_GHz = pts['quality']['f_res_spread_GHz']
        Q_winvar = pts['quality']['Q_window_relvar']; Q0 = pts['Q']
        primary = 'point'
    else:
        return dict(ok=False, reason='no physical pole (mode+point both failed)', nt_ckpt=int(nt), T_um=float(T_tot),
                    tag=tag)

    f_res_Hz = f_res_sim * C0_UM
    kappa_tot_2pi_GHz = kap_tot_sim * C

    # Cavity energy at the beta gate: linear (not log) least squares of U ~ U0 exp(-kappa t) with kappa fixed from
    # the pole, which recovers the cycle average.
    U_toff = None
    kap_b = float(mf_b['kappa_tot_sim']) if mf_b.get('ok') else kap_tot_sim
    if em_u.sum() >= 4 and kap_b > 0:
        wfit = np.exp(-kap_b * ts[em_u])
        U0 = float((Ut[em_u] * wfit).sum() / ((wfit * wfit).sum() + 1e-300))
        U_toff = U0 * float(np.exp(-kap_b * t_b))

    # kappa_wg = P_out / U. With a real-field overlap the plane phasor is alpha = 2 A_+, so
    # P_out = 1/2 |neff| sum(|E_t|^2) dA = 2 |neff| norm dA |A_+|^2, in the same units as U.
    kappa_wg_2pi_GHz = None; beta = None
    if have_mode and mf_b.get('ok') and mode_meta is not None and U_toff and U_toff > 0:
        # A_+ is the amplitude at the first trace sample at or after the gate; refer it to the gate itself
        A2 = abs(mf_b['A_plus']) ** 2 * float(np.exp(kap_b * (mf_b.get('t_A', t_b) - t_b)))
        P_out = 2.0 * mode_meta['neff'] * mode_meta['norm'] * mode_meta['dA'] * A2
        kappa_wg_sim = P_out / U_toff
        kappa_wg_2pi_GHz = float(kappa_wg_sim * C)
        beta = float(kappa_wg_sim / (kap_b + 1e-30))

    out = dict(
        ok=True, primary=primary,
        f_res_sim=float(f_res_sim), f_res_THz=float(f_res_Hz / 1e12),
        Q=float(Q0), kappa_tot_2pi_GHz=float(kappa_tot_2pi_GHz),
        kappa_wg_2pi_GHz=kappa_wg_2pi_GHz, beta=beta,
        n_probes=(1 if have_mode else 0) + (pts.get('n_probes', 0) if pts.get('ok') else 0),
        quality=dict(
            f_res_spread_GHz=float(f_stab_GHz) if f_stab_GHz == f_stab_GHz else np.nan,
            Q_window_relvar=float(Q_winvar) if Q_winvar == Q_winvar else np.nan,
            residual_median=float(residual),
            mode_vs_point_GHz=(abs(mf['f_res_sim'] - pts['f_res_sim']) * C0_UM / 1e9
                               if mf.get('ok') and pts.get('ok') else None),
            detuning_GHz=float((f_res_Hz - F_D2_HZ) / 1e9)))
    if pts.get('ok'):
        out['point_f_res_THz'] = float(pts['f_res_sim'] * C0_UM / 1e12)
        out['point_Q'] = float(pts['Q'])
        out['point_kappa_tot_2pi_GHz'] = float(pts['kappa_tot_2pi_GHz'])
        out['point_n_probes'] = int(pts.get('n_probes', 0))
    # Energy-decay cross-check, independent of the pencil
    if kap_e and kap_e > 0:
        out['Q_energy'] = float(f_res_sim * 2 * np.pi / kap_e)
        out['kappa_energy_2pi_GHz'] = float(kap_e * C)
    if kap_tot_sim > 0:
        out['n_ring_down_times'] = float((T_tot - t_off) * kap_tot_sim)
        if em.sum() >= 4:
            out['U_decay_ratio'] = float(Ut[em].max() / max(Ut[em].min(), 1e-300))
        if kap_e and kap_e > 0:
            ratio = float(kap_e / kap_tot_sim)
            out['kappa_energy_vs_pole'] = ratio
            out['energy_crosscheck_ok'] = bool(0.7 <= ratio <= 1.4)
    out['nt_ckpt'] = int(nt); out['T_um'] = float(T_tot); out['tag'] = tag
    out['t_off_frac'] = float(t_off / T_tot)
    out['beta_gate_frac'] = float(t_b / T_tot)
    out['u_fit_from_frac'] = float(t_u / T_tot)
    out['u_fit_n'] = int(em_u.sum())
    return out


# ── the fdtdx ring-down ──────────────────────────────────────────────────────────────────────────────────────────
def _fwd_avg(a, axis):
    """Forward half-cell average along ``axis``, edge cell repeated (it sits in the absorber)."""
    hi = np.take(a, np.r_[1:a.shape[axis], a.shape[axis] - 1], axis=axis)
    return 0.5 * (a + hi)


def run_ring_down(prob, theta, nt_ckpt=120000, ncyc=3.0, probe_dx_um=(0.0, 0.8, 1.6, -0.8, -1.6), nsnap=24,
                  tag='ckpt', band_frac=0.05, t_off_um=None, curl_order=2, npml=None, npml_t=None,
                  courant_factor=0.99, eps_skip_axes=(2,), beta_gate_frac=0.25, u_fit_frac=0.25, h_centre=True,
                  edge_bias=0.0, port_flux=True, port_gamma0=None, trace_samples_per_period=10.0,
                  snap_budget_bytes=12e9, log=print):
    """Forward-only fdtdx ring-down of the design ``theta``.

    The pole fit (``analyze_ring_down``) gives f_res, Q and kappa. beta is the mode-overlap estimate rescaled by the
    exact discrete Poynting flux through the port plane: gamma = flux / mode-overlap power of the same field, over
    two-period windows around the energy snapshots after the beta gate (the overlap is cavity selective, the flux has
    the exact power normalisation). The total energy 0.5 (eps|E|^2 + |H|^2), with H time-centred and the absorber
    excluded, is cycle-independent; the electric energy alone oscillates through zero twice per optical cycle.

    Args:
        prob: the problem (grid, defect_x, npml, f_target, m_out, ix_out, mode_neff, dt_ref, backend, rasterize).
        theta (dict): design parameters.
        nt_ckpt (int): run length in reference time steps ``prob.dt_ref`` (fdtdx picks its own step).
        ncyc (float): pulse width in carrier cycles. nsnap (int): number of energy snapshots.
        beta_gate_frac, u_fit_frac (float): start of the beta and energy-fit windows as fractions of the run.
        h_centre (bool): time-centre H in the energy. edge_bias (float): fabrication edge bias, um.
        port_flux (bool): rescale beta by the exact port flux.
        port_gamma0 (float): if given, beta = port_gamma0 * beta_mode instead of gamma * beta_mode, also when the
            port-flux windows are skipped. port_gamma0 is the factor of the pure guided mode of the feeder in this
            estimator's own field convention (raw Yee E on planes ix, ix+1, H at ix + 1/2): 1.1847 on 32/15 from a
            full-vector Yee-lattice mode solve (``betacheck guide`` reads 1.180 because its phasor detectors
            co-locate the components, a different convention). The gamma measured on the cavity's port field also
            counts the radiation that crosses the port plane (0.2-0.5% of the guided power at 16.8 ps on the 32/15
            designs, more at 4.2 ps) and jitters between neighbouring designs; the gradient sees neither. gamma is
            still measured and logged.
        trace_samples_per_period (float): the port and probe traces are recorded every k-th step, with k the largest
            stride that keeps at least this many samples per carrier period (the pole fit itself never uses more than
            one sample in five per period). On fine meshes a per-step full-plane trace does not fit in memory.
        snap_budget_bytes (float): device memory allowed for the energy snapshots; ``nsnap`` is lowered to fit.

    Returns:
        dict: as :func:`analyze_ring_down`, plus the port-flux quantities (beta_mode, port_gamma, beta_flux_raw).
    """
    import jax
    import jax.numpy as jnp
    import torch
    from fdtdx import (CustomTimeSignalProfile, PointDipoleSource, RectilinearGrid, SimulationConfig,
                       SimulationVolume, WaveCharacter, place_objects, run_fdtd)
    from fdtdx.core.switch import OnOffSwitch
    from fdtdx.objects.detectors.field import FieldDetector

    from .fields import eps_at_yee_points, mirror_boundaries

    t_start_wall = time.time()
    g = prob.grid
    nx, ny, nz = int(g.Nx), int(g.Ny), int(g.Nz)
    dx_um, dy_um, dz_um = float(g.dx), float(g.dy), float(g.dz)
    npml = int(prob.npml if npml is None else npml)
    npml_t = int(npml if npml_t is None else npml_t)
    xg = np.asarray(g.xg.detach().cpu())
    ixd = int(np.argmin(np.abs(xg - float(prob.defect_x))))
    t_total_s = float(nt_ckpt) * float(prob.dt_ref) / C0_UM
    f_target = float(prob.f_target)                                  # 1/um
    f0_hz = f_target * C0_UM
    sigma_t_s = float(ncyc) / (np.pi * f_target) / C0_UM
    t0_s = 5.0 * sigma_t_s

    def _edges(n, d):
        return (np.arange(n + 1, dtype=np.float64) - 0.5 * n) * d

    grid = RectilinearGrid(x_edges=_edges(nx, dx_um * 1e-6), y_edges=_edges(ny, dy_um * 1e-6),
                           z_edges=_edges(nz, dz_um * 1e-6))
    config = SimulationConfig(time=t_total_s, grid=grid, backend=getattr(prob, "backend", "gpu"), dtype=jnp.float32,
                              courant_factor=float(courant_factor), curl_order=int(curl_order), gradient_config=None)
    dt = float(config.time_step_duration)
    nt = int(config.time_steps_total)
    ts_s = np.arange(nt, dtype=np.float64) * dt
    k_tr = max(1, int(1.0 / (float(trace_samples_per_period) * f0_hz * dt)))     # trace stride (steps)
    # E^s and H at s +- 1/2 (two H rows per snapshot) for every snapshot: 3 float32 volumes each
    per_snap = (3 if h_centre else 2) * 3 * 4.0 * nx * ny * nz
    nsnap = int(max(8, min(int(nsnap), snap_budget_bytes // per_snap)))
    wf = np.exp(-0.5 * ((ts_s - t0_s) / sigma_t_s) ** 2) * np.sin(2.0 * np.pi * f0_hz * (ts_s - t0_s))

    volume = SimulationVolume(partial_grid_shape=(nx, ny, nz))
    bounds, cons = mirror_boundaries(volume, npml, npml_t)
    cons = list(cons)

    # Ey dipole on the mirror corner (y = 0 electric, z = 0 magnetic wall)
    src = PointDipoleSource(
        temporal_profile=CustomTimeSignalProfile(signal=jnp.asarray(wf, dtype=jnp.float32), time_step_duration=dt),
        wave_character=WaveCharacter(wavelength=1.0 / f_target * 1e-6),
        polarization=1, partial_grid_shape=(1, 1, 1), name="dip0")
    cons.append(src.place_relative_to(volume, axes=(0, 1, 2), own_positions=(-1, -1, -1),
                                      other_positions=(-1, -1, -1), margins=(ixd * dx_um * 1e-6, 0.0, 0.0)))

    have_mode = getattr(prob, 'm_out', None) is not None and hasattr(prob, 'ix_out')
    objs = [volume, src] + list(bounds.values())
    dets = {}

    def _at(det, ix, iy=0, iz=0):
        dets[det.name] = det
        objs.append(det)
        cons.append(det.place_relative_to(volume, axes=(0, 1, 2), own_positions=(-1, -1, -1),
                                          other_positions=(-1, -1, -1),
                                          margins=(ix * dx_um * 1e-6, iy * dy_um * 1e-6, iz * dz_um * 1e-6)))

    mode_meta = None
    if have_mode:
        mode_port, mode_meta = build_mode_port(prob)
        _at(FieldDetector(partial_grid_shape=(1, ny, nz), components=("Ey", "Ez"), reduce_volume=False,
                          exact_interpolation=False, switch=OnOffSwitch(interval=k_tr), name="mode"),
            int(mode_port['index']))

    # Point probes: raw Ey on the mirror-corner row (cross-check on the mode port and its fallback)
    probe_ix = [int(np.argmin(np.abs(xg - (float(prob.defect_x) + d)))) for d in probe_dx_um]
    for k, ix in enumerate(probe_ix):
        _at(FieldDetector(partial_grid_shape=(1, 1, 1), components=("Ey",), reduce_volume=True,
                          exact_interpolation=False, switch=OnOffSwitch(interval=k_tr), name=f"p{k}"), ix)

    # Energy snapshots: raw Yee E^n and H at n +- 1/2 (exact interpolation would co-locate the whole volume on
    # every step; the raw components give the standard discrete FDTD energy)
    snap_steps = sorted(set(np.linspace(int(0.15 * nt), nt - 2, int(nsnap)).astype(int).tolist()))
    h_steps = sorted(set(snap_steps) | {s_ - 1 for s_ in snap_steps}) if h_centre else list(snap_steps)
    for nm, comps, on in (("U", ("Ex", "Ey", "Ez"), snap_steps), ("Uh", ("Hx", "Hy", "Hz"), h_steps)):
        d = FieldDetector(partial_grid_shape=(nx, ny, nz), components=comps, reduce_volume=False,
                          exact_interpolation=False, switch=OnOffSwitch(fixed_on_time_steps=on), name=nm)
        dets[nm] = d
        objs.append(d)
        cons.append(d.place_at_center(volume))

    # Exact port flux: Ey, Ez on planes ix, ix+1 and Hy, Hz on plane ix (x = ix + 1/2), recorded only over
    # two-period windows centred on energy snapshots after the beta gate
    pf_meta = None
    if port_flux and have_mode:
        per = max(2, int(round(2.0 / (f0_hz * dt))))
        g_step = int(float(beta_gate_frac if beta_gate_frac is not None else 0.25) * nt)
        cands = [s_ for s_ in snap_steps if s_ >= g_step and s_ - per // 2 >= 1 and s_ - per // 2 + per < nt - 1]
        if cands:
            pick = sorted(set(np.linspace(0, len(cands) - 1, min(6, len(cands))).round().astype(int).tolist()))
            centres = [int(cands[i]) for i in pick]
            e_steps = sorted({int(c - per // 2 + q) for c in centres for q in range(per)})
            h_steps_pf = sorted(set(e_steps) | {s_ - 1 for s_ in e_steps})
            for nm, comps, shp, on in (("portE", ("Ey", "Ez"), (2, ny, nz), e_steps),
                                       ("portH", ("Hy", "Hz"), (1, ny, nz), h_steps_pf)):
                _at(FieldDetector(partial_grid_shape=shp, components=comps, reduce_volume=False,
                                  exact_interpolation=False, switch=OnOffSwitch(fixed_on_time_steps=on), name=nm),
                    int(prob.ix_out))
            pf_meta = dict(per=per, centres=centres, e_steps=e_steps, h_steps=h_steps_pf)

    key = jax.random.PRNGKey(0)
    objects, arrays, _params, config, _ = place_objects(object_list=objs, config=config, constraints=cons, key=key)

    if getattr(prob, 'subpixel', False):
        with torch.no_grad():
            inv_yee = prob.inv_eps_yee(theta, edge_bias).detach().cpu().numpy().astype(np.float64)
        eps_yee = 1.0 / inv_yee                                       # (3, nx, ny, nz), per-component effective eps
    else:
        _layout, eps_t = prob.rasterize(theta, edge_bias)
        eps_np = np.asarray(eps_t.detach().cpu().numpy().real, dtype=np.float64)
        eps_yee = eps_at_yee_points(np.clip(eps_np, 1.0, None), skip_axes=tuple(eps_skip_axes))   # (3, nx, ny, nz)
    cur = arrays.inv_permittivities
    arrays = arrays.aset("inv_permittivities", jnp.asarray((1.0 / eps_yee).astype(np.float32), cur.dtype))

    _, arrays = run_fdtd(arrays=arrays, objects=objects, config=config, key=key, show_progress=False)
    st = arrays.detector_states

    # Port traces on the mode's anchor grid, one row every k_tr steps (steps 0, k_tr, 2 k_tr, ...)
    tr_steps = np.arange(0, nt, k_tr)
    cols = []
    if have_mode:
        proj = mode_port['proj'].detach().cpu().numpy()

        def _project(m):
            """(n, 2, ny, nz) raw (Ey, Ez) on the port plane -> mode amplitude (n,)."""
            Ey = _fwd_avg(m[:, 0], -1)                               # node -> centre in z
            Ez = _fwd_avg(m[:, 1], -2)                               # node -> centre in y
            return (Ey * proj[1][None] + Ez * proj[2][None]).sum(axis=(-2, -1))

        m = np.asarray(st['mode']['fields'])                         # (n, 2, 1, ny, nz)
        m = m.reshape((m.shape[0], 2) + (ny, nz)) if m.ndim == 5 else m.reshape(m.shape[0], 2, ny, nz)
        if m.shape[0] != len(tr_steps):
            raise RuntimeError(f'mode trace has {m.shape[0]} rows, expected {len(tr_steps)} (stride {k_tr})')
        cols.append(_project(m))
    for k in range(len(probe_ix)):
        cols.append(np.asarray(st[f"p{k}"]['fields']).reshape(-1).astype(np.complex128))
    tr = np.stack(cols, axis=1)
    npt = 1 if have_mode else 0

    # Cavity energy. mu_r = 1 and fdtdx stores H in eta0-normalised units, so |H|^2 balances eps|E|^2. Each E
    # component is weighted by the permittivity the update used for it. Uh holds one row per step in h_steps:
    # H(s) is H^(s+1/2) relative to E^s and H(s-1) is H^(s-1/2); their mean is H at the time of E^s.
    Ue = np.asarray(st['U']['fields']).reshape((-1, 3, nx, ny, nz))
    Uh = np.asarray(st['Uh']['fields']).reshape((-1, 3, nx, ny, nz))
    dV = dx_um * dy_um * dz_um
    row = {st_: i for i, st_ in enumerate(h_steps)}
    H_lead = Uh[[row[s_] for s_ in snap_steps]]
    Hc = (0.5 * (Uh[[row[s_ - 1] for s_ in snap_steps]] + H_lead)) if h_centre else H_lead
    u = 0.5 * ((eps_yee[None] * Ue ** 2).sum(axis=1) + (Hc ** 2).sum(axis=1))
    # The absorber is excluded: field parked in a CPML decays on the absorber's own time scale, not the cavity's
    pml = np.zeros((nx, ny, nz), dtype=bool)
    for pml_obj in objects.pml_objects:
        pml[pml_obj.grid_slice] = True
    live = ~pml
    Ut = u[:, live].sum(axis=1) * dV
    Ut_all = u.sum(axis=(1, 2, 3)) * dV
    t_sim = ts_s * C0_UM                                             # s -> um/c
    t_tr = t_sim[tr_steps]
    ts = t_sim[np.asarray(snap_steps)]
    T_tot = float(nt * dt * C0_UM)
    t_src_off = float((t0_s + 6.0 * sigma_t_s) * C0_UM)

    out = analyze_ring_down(
        tr, t_tr, Ut, ts, f_target=f_target, t_src_off=t_src_off, T_tot=T_tot, nt=nt, have_mode=have_mode, npt=npt,
        mode_meta=mode_meta, band_frac=band_frac, t_off_um=t_off_um, tag=tag,
        beta_gate_um=None if beta_gate_frac is None else float(beta_gate_frac) * T_tot,
        u_fit_t0_um=None if u_fit_frac is None else float(u_fit_frac) * T_tot)
    out['engine'] = 'fdtdx'
    out['h_centre'] = bool(h_centre)
    out['port'] = 'mode'
    if pf_meta is not None and out.get('ok') and out.get('kappa_tot_2pi_GHz'):
        Ef = np.asarray(st['portE']['fields'], dtype=np.float64).reshape(-1, 2, 2, ny, nz)
        Hf = np.asarray(st['portH']['fields'], dtype=np.float64).reshape(-1, 2, ny, nz)
        erow = {s_: i for i, s_ in enumerate(pf_meta['e_steps'])}
        hrow = {s_: i for i, s_ in enumerate(pf_meta['h_steps'])}
        srow = {s_: i for i, s_ in enumerate(snap_steps)}
        ly, lz = ny - npml_t, nz - npml_t                            # live transverse region
        dA_m = dy_um * dz_um * 1e-12
        # The raw flux also counts the pulse's non-resonant guided light, still a sizable part of the outflow at the
        # gate for a slowly decaying cavity; the pole-fitted A_+ is cavity selective and only its power
        # normalisation is approximate, so beta = gamma * beta_mode.
        pm_scale = mode_meta['neff'] * mode_meta['norm'] * mode_meta['dA'] * 1e-12
        if int(mode_port['index']) != int(prob.ix_out):
            raise RuntimeError('the port-flux planes must start on the mode plane')
        a_pf = _project(Ef[:, :, 0])                                 # mode amplitude at each e_step
        kw, gam = [], []
        for c in pf_meta['centres']:
            Ps, Pm = [], []
            for q in range(pf_meta['per']):
                s_ = c - pf_meta['per'] // 2 + q
                e = Ef[erow[s_]]                                     # (Ey|Ez, plane ix|ix+1, ny, nz)
                h = 0.5 * (Hf[hrow[s_]] + Hf[hrow[s_ - 1]])          # H at E's time
                Sx = 0.5 * (e[0, 0] + e[0, 1]) * h[1] - 0.5 * (e[1, 0] + e[1, 1]) * h[0]
                Ps.append(-Sx[:ly, :lz].sum() * dA_m)                # guided power leaves toward -x
                Pm.append(pm_scale * abs(a_pf[erow[s_]]) ** 2)
            kw.append(299792458.0 * float(np.mean(Ps)) / (float(Ut[srow[c]]) * 1e-18) / (2 * np.pi * 1e9))
            gam.append(float(np.mean(Ps)) / float(np.mean(Pm)))
        gamma = float(np.median(gam))
        out['beta_mode'] = out.get('beta')
        out['kappa_wg_mode_2pi_GHz'] = out.get('kappa_wg_2pi_GHz')
        out['port_gamma'] = gamma
        out['port_gamma_windows'] = [float(v) for v in gam]
        out['beta_flux_raw'] = float(np.median(kw)) / float(out['kappa_tot_2pi_GHz'])
        if out.get('beta') is not None and out.get('kappa_wg_2pi_GHz') is not None:
            g_use = gamma if port_gamma0 is None else float(port_gamma0)
            out['beta'] = float(g_use * out['beta_mode'])
            out['kappa_wg_2pi_GHz'] = float(g_use * out['kappa_wg_mode_2pi_GHz'])
            out['port'] = 'flux-normalised' if port_gamma0 is None else f'mode x gamma0 {float(port_gamma0):.4f}'
    if port_gamma0 is not None and out.get('ok') and out.get('port') == 'mode' and out.get('beta') is not None:
        # no port-flux windows: beta is still the raw mode-overlap estimate, so apply the pure-mode factor here
        out['beta_mode'] = out['beta']
        out['kappa_wg_mode_2pi_GHz'] = out['kappa_wg_2pi_GHz']
        out['beta'] = float(port_gamma0 * out['beta_mode'])
        out['kappa_wg_2pi_GHz'] = float(port_gamma0 * out['kappa_wg_mode_2pi_GHz'])
        out['port'] = f'mode x gamma0 {float(port_gamma0):.4f}'
    if out.get('ok') and out.get('kappa_tot_2pi_GHz'):
        k_sim = float(out['kappa_tot_2pi_GHz']) * 2 * np.pi * 1e9 / C0_UM
        m_ = ts > float(out.get('u_fit_from_frac', 0.25)) * T_tot
        if m_.sum() >= 4:
            fl = Ut[m_] * np.exp(k_sim * ts[m_])
            out['U_ripple_pp'] = float(fl.max() / fl.min() - 1.0)
    out['U_pml_fraction'] = float(1.0 - Ut[-1] / (Ut_all[-1] + 1e-300))
    out['pml_cell_fraction'] = float(pml.mean())
    out['curl_order'] = int(curl_order)
    out['npml'] = npml
    out['npml_t'] = npml_t
    out['courant_factor'] = float(courant_factor)
    out['eps_skip_axes'] = list(eps_skip_axes)
    out['grid'] = [nx, ny, nz]
    out['dt_s'] = float(dt)
    out['nt_fdtdx'] = int(nt)
    out['nt_ckpt_wave'] = int(nt_ckpt)
    out['trace_stride'] = int(k_tr)
    out['nsnap'] = int(len(snap_steps))
    log(f"[ringdown/fdtdx] {tag}: nt={nt} (ref {nt_ckpt}) ok={out.get('ok')} "
        f"f_res={out.get('f_res_THz')} Q={out.get('Q')} beta={out.get('beta')} (port={out.get('port')}, "
        f"gamma={out.get('port_gamma', float('nan')):.4f}, mode-overlap beta={out.get('beta_mode', out.get('beta'))}, "
        f"raw-flux beta={out.get('beta_flux_raw', float('nan')):.4f}) "
        f"gate={out.get('t_off_frac', float('nan')):.2f} beta_gate={out.get('beta_gate_frac', float('nan')):.2f} "
        f"U_ripple={out.get('U_ripple_pp', float('nan')):.4f} {time.time() - t_start_wall:.1f}s")
    del arrays, st
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out
