"""Barrett-Kok heralded entanglement with the explicit atom + cavity model: fidelity and rate (scoring, numpy).

Protocol (Barrett & Kok, PRA 71, 060310 (2005)). Each node holds one 87Rb atom in (|u> + |d>)/sqrt2 with the bright
state |u> = |F=2,mF=2> and the dark state |d> = |F=1,mF=1>. Round 1: a resonant sigma+ pi pulse (Gaussian, intensity
FWHM t_p) drives |u> -> |F'=3,mF'=3> on both nodes; the two cavity outputs meet on a 50:50 coupler and the detectors,
gated open from t_gate after the pulse peak, record during the window [t_gate, t_gate + T]. Both atoms are then
flipped (|u> <-> |d>, ideal) and round 2 repeats round 1. An attempt succeeds on exactly one click in each round; the
heralded state is a Bell state in {|u d>, |d u>} up to a known sign. Attempts repeat every T_att.

Per node and round (C: cooperativity of the cycling transition at the atom, kappa: total cavity decay, beta: waveguide
fraction of the cavity decay, eta_fib: fibre-to-detector efficiency; detected cavity decay kappa_d = kappa beta eta_fib):
  bright atom (|u>, two-level cycling atom + cavity mode, Fock 0..nf-1, exact):
    chi(t)   the CLEAN amplitude: exactly one quantum jump in the whole round (any channel: cavity or free space), it is
             a detected cavity photon at time t, and the atom ends in |u>. Computed from the no-jump evolution
             (H_eff) forward to t, the detected jump sqrt(kappa_d) a, and the no-jump evolution after it.
    p(T)     the expected number of detected photons in the window (unconditioned master equation): clean or not.
  dark atom (|d> + cavity mode, exact): every sigma+ leg the pulse can drive from the states the atom reaches, i.e. the
    six levels |d>, |2',2'>, |2,1>, |2,2>, |3',3'>, |3',2> (F'=2,3 primed). Squared line strengths relative to the
    cycling transition: drive and cavity |d>-|2',2'> 1/2 (6.568 GHz above the carrier), |2,1>-|2',2'> 1/6 (-266.65 MHz),
    |2,1>-|3',2> 2/3 (resonant), |2,2>-|3',3'> 1 (resonant); free-space branching |2',2'> -> |d>, |2,1>, |2,2> =
    1/2, 1/6, 1/3 and |3',2> -> |2,1>, |2,2> = 2/3, 1/3 (pi decays are not cavity-coupled). A broadband pulse thus
    also transfers |d> coherently to |2,1> (Raman through |2',2'>), which is then driven like a bright atom.
    Outputs: s = |no-jump amplitude of |d>|^2, and after the round the probabilities R (back in |d> after a jump),
    U (in |2,2>), W (in |2,1>, with or without a jump), s + R + U + W = 1; ell(T) the expected number of detected
    photons from the dark atom in the window (all of them called leak photons).
The cavity mode couples sigma+ transitions only (the convention of the cooperativity C, defined on the cycling
transition); line strengths from the Rb-87 D2 Wigner 6j/CG factors.

Heralded state for atoms at cooperativities C_i (node A) and C_j (node B), positions frozen for the attempt. The two
branches are |u d> (A emits in round 1, B in round 2) and |d u>; in each branch each atom is bright in one round and
dark in the other. With O_ij(T) = int_W chi_i chi_j* dt:
    P_true,ij = (1/2) p_i p_j (1 - (U_i + U_j)/2) - (1/4) p_i p_j (ell_i + ell_j)
    <Psi|rho|Psi>_ij = (1/4) p_i p_j (s_i + R_i)(s_j + R_j) + (1/4) s_i s_j |O_ij|^2 - (1/8) p_i p_j (ell_i + ell_j)
P_true: a dark atom pumped to |2,2> in round 1 cannot emit in round 2; a leak photon on the other detector than the
bright one makes two clicks and rejects the attempt (removed with fidelity 1/2, the most such an event can carry).
<Psi|rho|Psi>: the populations that stay in the Bell subspace (a heralded event with any other jump leaves a which-path
record: no coherence, fidelity 1/2), and the coherence (both photons clean, no dark-atom jump). False heralds from
detected leak photons, counted with fidelity 0 (conservative; a replaced photon whose atom returns to |d> carries ~1/2):
    P_false,ij = (1/2)(p_i + p_j - p_i p_j)(ell_i + ell_j)          |uu>, |dd>: a bright pair in one round, a leak click in the other
               + (1/2)[(1 - p_i) p_j ell_j + (1 - p_j) p_i ell_i]   a leak click replaces a lost bright photon
An atom in |2,1> after round 1 (driven on |2,1>-|3',2> in round 2) is counted as heralding with probability p, fidelity 0.
Over the cloud (bin weights w): F = sum w_i w_j <Psi|rho|Psi>_ij / sum w_i w_j P_ij,  R = sum w_i w_j P_ij / T_att.
F is a population (incoherent) formula: with the full sigma+ couplings the |d> -> |2,1> transfers of the two rounds can
interfere through the flip, with a phase set by the sequence timing modulo the hyperfine period (146 ps). The formula
sits below the average over that phase (independent exact two-node, two-round simulation, C = 10 pair,
T = 1 ns: by 0.0014 at 100 ps, 0.0003 at 120 ps, 0.007 at 80 ps); the phase swing about the average is +-0.005 /
+-0.0008 / +-0.024.
Neglected (second order in small probabilities): two detected photons from one node in one round (p counts every
detected photon, so this only lowers F), dark counts, imperfect spin flips.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

from .master_equation import GAMMA, gate_time, omega

HFS_G = 2 * math.pi * 6.834682611e9            # 87Rb ground hyperfine splitting F=2 - F=1, rad/s
HFS_E32 = 2 * math.pi * 266.650e6              # 5P3/2 F'=3 - F'=2, rad/s
DELTA_LEAK = HFS_G - HFS_E32                   # |F=1> -> |F'=2> transition minus the carrier (= cavity): +6.568 GHz
# dark-atom levels and the sigma+ legs (ground, excited, squared line strength relative to the cycling |2,2>-|3',3'>,
# Rb-87 D2 Wigner 6j / CG); the same strengths set the drive and the cavity coupling of each leg
D_, E2, M_, U_, E33, E32 = range(6)            # |1,1>, |2',2'>, |2,1>, |2,2>, |3',3'>, |3',2>
SIGMA_PLUS = ((D_, E2, 0.5), (M_, E2, 1.0 / 6.0), (M_, E32, 2.0 / 3.0), (U_, E33, 1.0))
FREE_DECAY = ((D_, E2, 0.5), (M_, E2, 1.0 / 6.0), (U_, E2, 1.0 / 3.0), (U_, E33, 1.0), (M_, E32, 2.0 / 3.0),
              (U_, E32, 1.0 / 3.0))             # (ground, excited, branching)
U_LONG = 2e-6                                  # every excitation has decayed (free-space lifetime 26 ns)


def _grid(tp, t_gate, nstep):
    """Pulse grid on [-4 tp, ~4 tp] with the gate on grid point g (as master_equation.coincidences)."""
    ts = -4 * tp
    g = int(round(nstep * (t_gate - ts) / (8 * tp)))
    h = (t_gate - ts) / g
    return ts + h * np.arange(nstep + 1), h, g


def _superop(H, Ls):
    """Column-major Liouvillian of H and jump operators Ls."""
    n = H.shape[0]
    I = np.eye(n)
    L = -1j * (np.kron(I, H) - np.kron(H.T, I))
    for J in Ls:
        JdJ = J.conj().T @ J
        L += np.kron(J.conj(), J) - 0.5 * np.kron(I, JdJ) - 0.5 * np.kron(JdJ.T, I)
    return L


def _int_expm(L, T):
    """(int_0^T e^{L s} ds, e^{L T})."""
    n = L.shape[0]
    M = np.zeros((2 * n, 2 * n), complex); M[:n, :n] = L; M[:n, n:] = np.eye(n)
    E = expm(M * T)
    return E[:n, n:], E[:n, :n]


def _evolve(M0, M1, Om_fn, y0, t, rtol=1e-10, atol=1e-13, backward=False):
    """y' = (M0 + Omega(t) M1) y on the grid t (forward), or the row-vector equation y' = -y (M0 + Omega M1) from
    t[-1] back to t[0] (backward); returns y on every grid point (len(t), n)."""
    from scipy.integrate import solve_ivp
    if backward:
        f = lambda tt, y: -(y @ (M0 + Om_fn(tt) * M1))
        sol = solve_ivp(f, (t[-1], t[0]), y0, t_eval=t[::-1], method='DOP853', rtol=rtol, atol=atol)
        return sol.y.T[::-1]
    f = lambda tt, y: (M0 + Om_fn(tt) * M1) @ y
    sol = solve_ivp(f, (t[0], t[-1]), y0, t_eval=t, method='DOP853', rtol=rtol, atol=atol)
    return sol.y.T


class _Fock:
    def __init__(self, nf):
        self.nf = nf
        self.a = np.diag(np.sqrt(np.arange(1, nf)), 1).astype(complex)
        self.I = np.eye(nf, dtype=complex)


class BrightNode:
    """Cycling atom + cavity: the clean amplitude chi and the detected-photon density on the window."""

    def __init__(self, C, kappa, beta, eta_fib=0.99, tp=80e-12, t_gate=None, nstep=640, nf=3):
        self.tp, self.t_gate = tp, t_gate
        f = _Fock(nf)
        sm = np.array([[0, 1], [0, 0]], complex)                     # |g><e| in the basis (g, e)
        A = lambda op: np.kron(op, f.I)
        a = np.kron(np.eye(2), f.a)
        self.a, smA = a, A(sm)
        g = math.sqrt(C * kappa * GAMMA / 4.0)
        kd = kappa * beta * eta_fib
        self.kd = kd
        Hc = g * (a.conj().T @ smA + smA.conj().T @ a)
        Hd = 0.5 * (smA + smA.conj().T)
        loss = 0.5 * (kappa * a.conj().T @ a + GAMMA * smA.conj().T @ smA)
        Ls = [math.sqrt(kappa) * a, math.sqrt(GAMMA) * smA]
        t, h, ig = _grid(tp, t_gate, nstep)
        self.t, self.h, self.ig = t, h, ig
        Om_fn = lambda tt: float(omega(np.asarray(tt), tp))
        n = 2 * nf
        psi0 = np.zeros(n, complex); psi0[0] = 1.0                    # |g, 0>
        M0 = -1j * (Hc - 1j * loss); M1 = -1j * Hd
        psi = _evolve(M0, M1, Om_fn, psi0, t)
        self.g, self.kappa, self.nf, self.psi_end = g, kappa, nf, psi[-1]
        b = _evolve(M0, M1, Om_fn, psi0.conj(), t, backward=True)    # <g,0| U_eff(te, t): after the pulse <g,0| stays
        self.chi_pulse = math.sqrt(kd) * np.einsum('ki,ij,kj->k', b, a, psi)   # on the pulse grid
        # after the pulse: chi(t) = sqrt(kd) <g,0| a e^{-i H_eff (t - te)} psi(te) = sum_p c_p e^{lam_p (t - te)}
        Heff0 = Hc - 1j * loss
        ev, V = np.linalg.eig(-1j * Heff0)
        self.lam = ev
        self.c = math.sqrt(kd) * (psi0.conj() @ a @ V) * np.linalg.solve(V, psi[-1])
        # unconditioned master equation for the detected-photon density
        L0 = _superop(Hc, Ls); Ld = _superop(Hd, [])
        r = _evolve(L0, Ld, Om_fn, np.outer(psi0, psi0.conj()).reshape(-1, order='F'), t)
        self.nop = (a.conj().T @ a).reshape(-1, order='F').conj()   # Tr(a^dag a rho) = nop . vec(rho)
        self.ndet_pulse = kd * np.real(r @ self.nop)
        self.L0, self.r_end = L0, r[-1]
        self.te = t[-1]

    def p(self, T):
        """Expected detected photons in [t_gate, t_gate + T]."""
        return _window_count(self, T, self.ndet_pulse, self.kd)

    def p_inf_total(self):
        """Expected detected photons after the gate, any time."""
        return self.p(U_LONG)


def _window_count(node, T, dens_pulse, kd):
    """int of a detected-photon density over [t_gate, t_gate + T]: trapezoid on the pulse grid, exact after it."""
    t, h, ig = node.t, node.h, node.ig
    tw = node.t_gate + T
    if tw <= node.te:
        k = int(math.floor((tw - t[ig]) / h)) + ig
        k = min(k, len(t) - 2)
        seg = dens_pulse[ig:k + 1]
        val = h * (seg.sum() - 0.5 * seg[0] - 0.5 * seg[-1]) if k > ig else 0.0
        frac = (tw - t[k]) / h                                     # linear interpolation in the last cell
        d0, d1 = dens_pulse[k], dens_pulse[k + 1]
        return val + h * frac * (d0 + 0.5 * frac * (d1 - d0))
    seg = dens_pulse[ig:]
    val = h * (seg.sum() - 0.5 * seg[0] - 0.5 * seg[-1])
    if not hasattr(node, '_post'):                                # nop . e^{L0 s} rho(te) = sum_p u_p e^{lam_p s}
        lam, V = np.linalg.eig(node.L0)
        node._post = (lam, (node.nop @ V) * np.linalg.solve(V, node.r_end))
    lam, u = node._post
    return val + kd * float(np.real(u @ _expint(lam, tw - node.te)))


def _expint(lam, tau):
    """(e^{lam tau} - 1) / lam, = tau at lam = 0."""
    lam = np.asarray(lam)
    small = np.abs(lam * tau) < 1e-8
    safe = np.where(small, 1.0, lam)
    return np.where(small, tau * (1 + 0.5 * lam * tau), np.expm1(safe * tau) / safe)



class DarkNode:
    """|F=1,mF=1> atom under the same pulse: leak scattering, final populations, detected leak photons."""

    def __init__(self, C, kappa, beta, eta_fib=0.99, tp=80e-12, t_gate=None, nstep=640, nf=3):
        self.tp, self.t_gate = tp, t_gate
        f = _Fock(nf)
        nl = 6
        P = lambda i, j: np.outer(np.eye(nl)[i], np.eye(nl)[j]).astype(complex)
        A = lambda op: np.kron(op, f.I)
        a = np.kron(np.eye(nl), f.a)
        g = math.sqrt(C * kappa * GAMMA / 4.0)
        kd = kappa * beta * eta_fib
        self.kd = kd
        # frame: |d> at 0, F=2 ground states at the ground splitting, every excited state and every photon shifted by the
        # carrier (= cavity) frequency, so |2',2'> sits at +6.568 GHz and the F'=3 states at the ground splitting
        H0 = A(np.diag([0.0, DELTA_LEAK, HFS_G, HFS_G, HFS_G, HFS_G]).astype(complex))
        Hd = sum(0.5 * math.sqrt(S) * (A(P(e, gr)) + A(P(gr, e))) for gr, e, S in SIGMA_PLUS)
        Hc = sum(g * math.sqrt(S) * (a.conj().T @ A(P(gr, e))) for gr, e, S in SIGMA_PLUS)
        Hc = Hc + Hc.conj().T
        Ls = [math.sqrt(kappa) * a] + [math.sqrt(GAMMA * bf) * A(P(gr, e)) for gr, e, bf in FREE_DECAY]
        loss = 0.5 * sum(J.conj().T @ J for J in Ls)
        t, h, ig = _grid(tp, t_gate, nstep)
        self.t, self.h, self.ig = t, h, ig
        Om_fn = lambda tt: float(omega(np.asarray(tt), tp))
        n = nl * nf
        psi0 = np.zeros(n, complex); psi0[0] = 1.0                    # |d, 0>
        psi = _evolve(-1j * (H0 + Hc - 1j * loss), -1j * Hd, Om_fn, psi0, t)[-1]
        self.d = complex(psi0.conj() @ psi)                           # |d,0> is decoupled once the pulse is over
        L0 = _superop(H0 + Hc, Ls); Ld = _superop(Hd, [])
        r = _evolve(L0, Ld, Om_fn, np.outer(psi0, psi0.conj()).reshape(-1, order='F'), t)
        self.nop = (a.conj().T @ a).reshape(-1, order='F').conj()
        self.ndet_pulse = kd * np.real(r @ self.nop)
        self.L0, self.r_end, self.te = L0, r[-1], t[-1]
        rho_inf = (expm(L0 * U_LONG) @ r[-1]).reshape(n, n, order='F')
        pops = np.real(np.diag(rho_inf)).reshape(nl, nf).sum(1)
        self.s = abs(self.d) ** 2
        self.R, self.W, self.U = pops[D_] - self.s, pops[M_], pops[U_]
        self.excited_left = pops[E2] + pops[E33] + pops[E32]          # must be ~0
        self.trace = pops.sum()

    def ell(self, T):
        return _window_count(self, T, self.ndet_pulse, self.kd)


class BarrettKok:
    """Fidelity and rate over a cloud of cooperativities (bins Cb with weights wb) for one cavity (kappa, beta)."""

    def __init__(self, Cb, wb, kappa, beta, eta_fib=0.99, tp=80e-12, gate='3sigma_field', T_att=5e-6, nstep=640, nf=3):
        self.Cb, self.wb = np.asarray(Cb, float), np.asarray(wb, float)
        self.t_gate = gate_time(gate, tp)
        self.T_att = T_att
        kw = dict(eta_fib=eta_fib, tp=tp, t_gate=self.t_gate, nstep=nstep, nf=nf)
        self.bright = [BrightNode(C, kappa, beta, **kw) for C in self.Cb]
        self.dark = [DarkNode(C, kappa, beta, **kw) for C in self.Cb]
        b0 = self.bright[0]
        self.t, self.h, self.ig, self.te = b0.t, b0.h, b0.ig, b0.te
        X = np.array([b.chi_pulse[self.ig:] for b in self.bright])         # (K, n_window_pulse)
        self._Xp = X
        self.lam = np.array([b.lam for b in self.bright]); self.c = np.array([b.c for b in self.bright])
        self.s = np.array([d.s for d in self.dark]); self.R = np.array([d.R for d in self.dark])
        self.U = np.array([d.U for d in self.dark]); self.W = np.array([d.W for d in self.dark])

    def overlaps(self, T):
        """O_ij(T) = int_{t_gate}^{t_gate+T} chi_i chi_j* dt (K, K)."""
        h, X = self.h, self._Xp
        tw = self.t_gate + T
        if tw <= self.te:
            m = int(math.floor((tw - self.t[self.ig]) / h))
            m = min(m, X.shape[1] - 2)
            frac = (tw - self.t[self.ig + m]) / h
            Xm = X[:, :m + 1]
            wts = np.full(m + 1, h); wts[0] = wts[-1] = h / 2
            if m == 0:
                wts[:] = 0.0
            O = (Xm * wts) @ Xm.conj().T
            x0, x1 = X[:, m], X[:, m + 1]
            xf = x0 + frac * (x1 - x0)                                    # trapezoid over the partial cell
            O += 0.5 * frac * h * (np.outer(x0, x0.conj()) + np.outer(xf, xf.conj()))
            return O
        wts = np.full(X.shape[1], h); wts[0] = wts[-1] = h / 2
        O = (X * wts) @ X.conj().T
        tau = tw - self.te
        lam_i = self.lam[:, None, :, None]; lam_j = self.lam.conj()[None, :, None, :]
        Ssum = lam_i + lam_j
        E = _expint(Ssum, tau)
        O += np.einsum('ip,jq,ijpq->ij', self.c, self.c.conj(), E)
        return O

    def at(self, T):
        """dict(R, F, P, parts) at window T (s)."""
        p = np.array([b.p(T) for b in self.bright]); ell = np.array([d.ell(T) for d in self.dark])
        O = self.overlaps(T)
        w = self.wb
        pp = np.outer(p, p)
        ls = ell[:, None] + ell[None, :]
        P_true = 0.5 * pp * (1.0 - 0.5 * (self.U[:, None] + self.U[None, :])) - 0.25 * pp * ls
        P_false = (0.5 * (p[:, None] + p[None, :] - pp) * ls + 0.5 * ((1 - p)[:, None] * (p * ell)[None, :]
                   + (p * ell)[:, None] * (1 - p)[None, :]))
        sr = self.s + self.R
        num = 0.25 * pp * np.outer(sr, sr) + 0.25 * np.outer(self.s, self.s) * np.abs(O) ** 2 - 0.125 * pp * ls
        W2 = np.outer(w, w)
        Pt, Pf, Nm = (W2 * P_true).sum(), (W2 * P_false).sum(), (W2 * num).sum()
        Pc = 0.5 * (W2 * np.outer(np.real(np.diag(O)), np.real(np.diag(O)))).sum()
        return dict(T=T, R=(Pt + Pf) / self.T_att, F=Nm / (Pt + Pf), P_true=Pt, P_false=Pf,
                    p_mean=float(w @ p), clean_frac=Pc / (0.5 * (W2 * pp).sum()),
                    coh=(W2 * 0.25 * np.outer(self.s, self.s) * np.abs(O) ** 2).sum() / (0.25 * (W2 * pp).sum()))

    def window_for_rate(self, R_floor, lo=1e-12, hi=30e-9, n=60):
        """Narrowest window with R >= R_floor (R grows with T)."""
        if self.at(hi)['R'] < R_floor:
            return None
        for _ in range(n):
            mid = math.sqrt(lo * hi)
            if self.at(mid)['R'] >= R_floor:
                hi = mid
            else:
                lo = mid
        return hi

    def max_rate_at(self, F_target, Ts):
        """Widest window on the grid Ts (refined by bisection) with F >= F_target; None if no window reaches it."""
        Fs = [self.at(T)['F'] for T in Ts]
        ok = [i for i, F in enumerate(Fs) if F >= F_target]
        if not ok:
            return None
        i = ok[-1]
        if i == len(Ts) - 1:
            return Ts[-1]
        lo, hi = Ts[i], Ts[i + 1]
        for _ in range(40):
            mid = math.sqrt(lo * hi)
            if self.at(mid)['F'] >= F_target:
                lo = mid
            else:
                hi = mid
        return lo


def _window_counts_checked(node, Ts, dens_pulse, kd, n_check=3, rtol=1e-8):
    """_window_count on every T of Ts; the post-pulse eigen-decomposition is checked against the exact integral
    (int_expm) at n_check windows past the pulse and replaced by it everywhere if they differ (a near-defective
    Liouvillian, e.g. at critical damping)."""
    vals = np.array([_window_count(node, T, dens_pulse, kd) for T in Ts])
    seg = dens_pulse[node.ig:]
    pulse_part = node.h * (seg.sum() - 0.5 * seg[0] - 0.5 * seg[-1])
    exact = lambda T: pulse_part + kd * float(np.real(node.nop @ (_int_expm(node.L0, node.t_gate + T - node.te)[0]
                                                                 @ node.r_end)))
    past = [i for i, T in enumerate(Ts) if node.t_gate + T > node.te]
    chk = [past[int(k)] for k in np.linspace(0, len(past) - 1, n_check)] if past else []
    ok = all(abs(vals[i] - exact(Ts[i])) <= rtol * max(abs(vals[i]), 1e-300) + 1e-18 for i in chk)
    if not ok:
        for i in past:
            vals[i] = exact(Ts[i])
    return vals, ok


# ── the single-node table (its dark-atom no-jump s weights objective_v6 with --dark_nojump) ─────────────────────
# ln C in [-6, 6.25] (step 0.125), kappa/2pi in 3.67 GHz .. 2.39 THz (30 points uniform in ln kappa, on the nodes of
# the explicit-cavity coincidence table's 1.5..400 GHz grid, extended; Barrett-Kok favours low Q), windows 10 ps .. 30 ns
# (192 points, uniform in ln T). Every quantity is normalized to beta = eta_fib = 1: p, ell and the overlap scale with
# beta eta_fib, chi with its root; s, R, U, W do not depend on it.
TABLE_LNC = np.arange(-6.0, 6.25 + 1e-9, 0.125)
TABLE_LNK = np.log(2 * np.pi * 1e9 * 1.5 * (400.0 / 1.5) ** (np.arange(4, 34) / 25))
TABLE_T = np.geomspace(1e-11, 3e-8, 192)


def table_point(lnC, lnk, tp, t_gate, nstep=1280, nf_bright=4, nf_dark=3):
    """The single-node quantities at one (C, kappa), beta = eta_fib = 1 (see make_table)."""
    C, kappa = math.exp(lnC), math.exp(lnk)
    kw = dict(eta_fib=1.0, tp=tp, t_gate=t_gate, nstep=nstep)
    b = BrightNode(C, kappa, 1.0, nf=nf_bright, **kw)
    d = DarkNode(C, kappa, 1.0, nf=nf_dark, **kw)
    # the detected amplitude itself (kd = kappa here), not chi / sqrt(kappa): at fixed C it is flat in kappa in the
    # bad-cavity limit, where chi / sqrt(kappa) goes as kappa^-1/2 and its cubic interpolation ripples cell by cell
    chi = b.chi_pulse[b.ig:]
    nf = b.nf                                                        # basis (atom g/e) x Fock: |g,1> = 1, |e,0> = nf
    x0 = math.sqrt(kappa) * b.psi_end[1]
    v0 = math.sqrt(kappa) * (-1j * b.g * b.psi_end[nf] - 0.5 * kappa * b.psi_end[1])   # d/dt chi just after the pulse
    p, ok_b = _window_counts_checked(b, TABLE_T, b.ndet_pulse, b.kd)
    ell, ok_d = _window_counts_checked(d, TABLE_T, d.ndet_pulse, d.kd)
    return dict(chi=chi.real, x0=x0.real, v0=v0.real, p=p, ell=ell, s=d.s, R=d.R, U=d.U, W=d.W,
                p_inf=b.p_inf_total(),
                diag=np.array([np.abs(chi.imag).max() / max(np.abs(chi.real).max(), 1e-300),
                               (abs(x0.imag) + abs(v0.imag)) / max(abs(x0) + abs(v0) / kappa, 1e-300),
                               abs(x0 - chi[-1]) / max(abs(x0), 1e-300), abs(d.trace - 1.0), d.excited_left,
                               float(ok_b), float(ok_d)]))


def _table_job(a):
    i, j, args = a
    return i, j, table_point(*args)


def make_table(tp, gate, path, nstep=1280, nf_bright=4, nf_dark=3, processes=1, log=print):
    """Tabulate the single-node quantities on (ln kappa, ln C) for the Barrett-Kok objective and save them to path:
    chi (the clean amplitude on the pulse grid from the gate to the end of the pulse, real), x0, v0 (its value and
    slope at the end of the pulse, which fix the two-pole amplitude after it), p and ell on the window grid, s, R, U,
    W; all at beta = eta_fib = 1."""
    import multiprocessing as mp
    t_gate = gate_time(gate, tp)
    t, h, ig = _grid(tp, t_gate, nstep)
    nk, nC = len(TABLE_LNK), len(TABLE_LNC)
    jobs = [(i, j, (float(TABLE_LNC[j]), float(TABLE_LNK[i]), tp, t_gate, nstep, nf_bright, nf_dark))
            for i in range(nk) for j in range(nC)]
    out = {}
    with mp.get_context('fork').Pool(processes) as pool:
        for n, (i, j, r) in enumerate(pool.imap_unordered(_table_job, jobs)):
            out[i, j] = r
            if (n + 1) % 100 == 0:
                log(f'{n + 1}/{len(jobs)}')
    stack = lambda key: np.array([[out[i, j][key] for j in range(nC)] for i in range(nk)])
    diag = stack('diag')
    np.savez(path, lnC=TABLE_LNC, lnkappa=TABLE_LNK, T=TABLE_T, tp=tp, gate=gate, t_gate=t_gate, h=h,
             t_pulse=t[ig:], te=t[-1], nstep=nstep, nf_bright=nf_bright, nf_dark=nf_dark, gamma=GAMMA,
             chi=stack('chi'), x0=stack('x0'), v0=stack('v0'), p=stack('p'), ell=stack('ell'), s=stack('s'),
             R=stack('R'), U=stack('U'), W=stack('W'), p_inf=stack('p_inf'), diag=diag,
             chi_norm='detected',
             model='Barrett-Kok single-node quantities (barrett_kok.BrightNode / DarkNode), beta = eta_fib = 1')
    names = ('chi imag/real', 'x0,v0 imag', 'x0 vs chi(te)', 'dark trace - 1', 'dark excited left')
    log('max ' + ', '.join(f'{nm} {diag[..., k].max():.2e}' for k, nm in enumerate(names))
        + f'; eigen-decomposition replaced at {int((diag[..., 5] == 0).sum())} bright, '
          f'{int((diag[..., 6] == 0).sum())} dark points')
    return path


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(description='tabulate the Barrett-Kok single-node quantities')
    ap.add_argument('--tp_ps', type=float, default=120.0)
    ap.add_argument('--gate', default='3sigma_field')
    ap.add_argument('--nstep', type=int, default=1280)
    ap.add_argument('--processes', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = a.out or str(Path(__file__).resolve().parent / 'data' / f'bk_tp{a.tp_ps:.0f}_gate{a.gate}.npz')
    make_table(a.tp_ps * 1e-12, a.gate, out, nstep=a.nstep, processes=a.processes)
    print('saved', out)
