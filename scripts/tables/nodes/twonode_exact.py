"""Exact gated 'pairs' HOM coincidences of two independent nodes from single-node correlation functions.

With independent nodes and the relative drive phase averaged (four phases: exact, no harmonic above e^{2i phi}), only
the moments with as many b as b^dag per node survive, and the c-d pair density (c, d = (a +- b)/sqrt2) is

    G_cd(t1, t2) = 1/4 [G2_A + G2_B + I_A(t1) I_B(t2) + I_B(t1) I_A(t2) - 2 Re g1_A(t1, t2) g1_B(t1, t2)^*]

(the same for d-c). Summed over both orderings, with both detections after the gate and |t2 - t1| <= T:

    P_ref(T) = (N2_A(T) + N2_B(T)) / 2 + X_AB(T) / 2,   X_AB = int int_{|t1 - t2| <= T} I_A(t1) I_B(t2)
    N_int(T) = P_ref - P_hom = int int_{t1 <= t2 <= t1 + T} Re g1_A(t1, t2) g1_B(t1, t2)^*

with I = <J^dag J>, g1(t1, t2) = <J^dag(t1) J(t2)> (quantum regression: Tr[J Lambda(t2, t1)[rho(t1) J^dag]]) and N2
the same-node pair count (cav_node.node). On the pulse grid (gate on a grid point) everything is propagated step by step;
after the pulse (t0 = 4 t_p) the Liouvillian is constant and every integral is done in its eigenbasis, analytically.
"""
import os, sys, math, numpy as np
from scipy.linalg import expm, eig
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atomcavity.master_equation import omega, spre, spost, D, GAMMA, gate_sigma
from cav_node import node as node_N1N2

vec = lambda M: M.reshape(-1, order='F')


def phi(x, T):
    """(e^{x T} - 1) / x, elementwise (x complex array, T scalar >= 0)."""
    x = np.asarray(x, complex)
    small = np.abs(x) * T < 1e-8
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        v = np.expm1(x * T) / np.where(small, 1.0, x)
    return np.where(small, T + 0.5 * x * T * T, v)


class Node:
    def __init__(self, C, kappa, explicit=True, tp=80e-12, beta=1.0, eta=0.99, nstep=2000, nfock=3, Ts=None):
        if explicit:
            g = math.sqrt(C * kappa * GAMMA / 4)
            sm2 = np.array([[0, 1], [0, 0]], complex); a = np.diag(np.sqrt(np.arange(1, nfock)), 1).astype(complex)
            s = np.kron(sm2, np.eye(nfock)); A = np.kron(np.eye(2), a)
            H0 = g * (A.conj().T @ s + s.conj().T @ A)
            L0 = -1j * (spre(H0) - spost(H0)) + D(math.sqrt(GAMMA) * s) + D(math.sqrt(kappa) * A)
            J = math.sqrt(kappa * beta * eta) * A
        else:
            s = np.array([[0, 1], [0, 0]], complex)
            L0 = D(math.sqrt(GAMMA * (1 + C)) * s); J = math.sqrt(GAMMA * C * beta * eta) * s
        Hd = 0.5 * (s + s.conj().T); Lh = -1j * (spre(Hd) - spost(Hd))
        n = s.shape[0]; d2 = n * n
        self.trn = vec((J.conj().T @ J).T)                  # Tr[J^dag J rho]
        self.trJ = vec(J.T)                                 # Tr[J Y]
        SJ = spost(J.conj().T)                              # rho -> rho J^dag
        tg = gate_sigma(tp); ts = -4 * tp
        if tg <= ts:                                     # ungated: count from the grid start
            gi, h = 0, 8 * tp / nstep
        else:
            gi = int(round(nstep * (tg - ts) / (8 * tp))); h = (tg - ts) / gi
        N = nstep
        self.h, self.g, self.N, self.tg = h, gi, N, tg
        self.tk = ts + h * np.arange(N + 1); self.t0 = self.tk[-1]
        Gs = [expm((L0 + omega(self.tk[k] + h / 2, tp) * Lh) * h) for k in range(N)]
        R = np.zeros((N + 1, d2), complex); R[0, 0] = 1.0
        for k in range(N):
            R[k + 1] = Gs[k] @ R[k]
        self.I = np.real(R @ self.trn)                      # intensity on the pulse grid
        lam, V = eig(L0); Vi = np.linalg.inv(V)
        self.recon = float(np.abs(V @ np.diag(lam) @ Vi - L0).max() / np.abs(L0).max())
        z = int(np.argmin(np.abs(lam)))
        self.lam, self.z = lam, z
        self.mask = np.ones(len(lam), bool); self.mask[z] = False
        cN = Vi @ R[-1]
        self.bI = (self.trn @ V) * cN                       # I(t0 + u) = sum_l bI_l e^{lam_l u}
        self.ell = self.trJ @ V                             # g1 readout in the eigenbasis
        self.P = Vi @ SJ @ V
        self.c = cN
        # g1 on the pulse grid: rows m = g..N (t1 = t_m), columns n (t2 = t_n, n >= m); alpha = tail coefficients
        M = N - gi + 1
        self.g1p = np.zeros((M, N + 1), complex)
        Y = np.zeros((d2, M), complex)
        for nn in range(gi, N + 1):
            j = nn - gi
            Y[:, j] = SJ @ R[nn]
            self.g1p[:j + 1, nn] = self.trJ @ Y[:, :j + 1]
            if nn < N:
                Y[:, :j + 1] = Gs[nn] @ Y[:, :j + 1]
        self.alpha = self.ell[None, :] * (Vi @ Y).T          # (M, n_eig): g1(t_m, t0 + u) = sum_k alpha_mk e^{lam_k u}
        # yield and same-node pairs from the independent single-node code (same grid)
        self.N1, self.N2 = node_N1N2(C, kappa, Ts if Ts is not None else [1e-9], explicit=explicit, tp=tp, beta=beta,
                                     eta=eta, nstep=nstep, nfock=nfock)
        # post-gate yield from this code (check against N1)
        w = np.full(N + 1, h); w[:gi] = 0; w[gi] = w[-1] = h / 2
        self.w = w
        lm = self.mask
        self.N1_here = float((self.I * w).sum() + np.real((self.bI[lm] * (-1.0 / lam[lm])).sum()))


def _trap_cum(y, h):
    c = np.zeros_like(y); c[..., 1:] = np.cumsum(0.5 * h * (y[..., 1:] + y[..., :-1]), axis=-1)
    return c


def X_ordered(A, B, T):
    """int int_{tg <= t1 <= t2 <= t1 + T} I_A(t1) I_B(t2)."""
    h, g, N, tk, t0 = A.h, A.g, A.N, A.tk, A.t0
    FB = _trap_cum(B.I, h)                                   # cumulative from tk[0] (only differences are used)
    tot = 0.0
    for m in range(g, N + 1):
        if A.w[m] == 0:
            continue
        tm = tk[m]; tend = min(tm + T, t0)
        inner = np.interp(tend, tk, FB) - FB[m]
        if tm + T > t0:
            inner += np.real((B.bI * phi(B.lam, tm + T - t0)).sum())
        tot += A.w[m] * A.I[m] * inner
    la, lb = A.lam[A.mask], B.lam[B.mask]
    a, b = A.bI[A.mask], B.bI[B.mask]
    tot += np.real((a[:, None] * (b * phi(lb, T))[None, :] * (-1.0 / (la[:, None] + lb[None, :]))).sum())
    return float(tot)


def N_int(A, B, T):
    """int int_{tg <= t1 <= t2 <= t1 + T} Re g1_A(t1, t2) g1_B(t1, t2)^*."""
    h, g, N, tk, t0 = A.h, A.g, A.N, A.tk, A.t0
    tot = 0.0
    lamAB = A.lam[:, None] + B.lam.conj()[None, :]
    for j, m in enumerate(range(g, N + 1)):
        prod = A.g1p[j, m:] * B.g1p[j, m:].conj()
        cum = _trap_cum(np.real(prod), h)
        lag = tk[m:] - tk[m]
        inner = np.interp(min(T, lag[-1]), lag, cum)
        if tk[m] + T > t0:
            inner += np.real((A.alpha[j][:, None] * B.alpha[j].conj()[None, :] * phi(lamAB, tk[m] + T - t0)).sum())
        tot += A.w[m] * inner
    # both after t0: g1(t0 + s, t0 + s + tau) = sum_k ell_k e^{lam_k tau} sum_j P_kj e^{lam_j s} c_j
    ja, jb = A.mask, B.mask
    PA = A.P[:, ja] * A.c[ja][None, :]; PB = B.P[:, jb] * B.c[jb][None, :]
    S = -1.0 / (A.lam[ja][:, None] + B.lam[jb].conj()[None, :])
    Mkl = PA @ S @ PB.conj().T                               # sum_{j,n} PA_kj c_j conj(PB_ln c_n) (-1/(lam_j + mu_n^*))
    tot += np.real((A.ell[:, None] * B.ell.conj()[None, :] * phi(lamAB, T) * Mkl).sum())
    return float(tot)


def pair(A, B, Ts):
    """(P_ref(T), P_hom(T)) arrays for the windows Ts (A, B built with the same Ts)."""
    Pr, Ph = [], []
    for i, T in enumerate(Ts):
        X = X_ordered(A, B, T) + X_ordered(B, A, T)
        pr = 0.5 * (A.N2[i] + B.N2[i]) + 0.5 * X
        Pr.append(pr); Ph.append(pr - N_int(A, B, T))
    return np.array(Pr), np.array(Ph)
