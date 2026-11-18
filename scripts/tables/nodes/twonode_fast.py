"""Vectorized (all windows at once) version of twonode_exact: same quantities, same grid, pruned eigenmodes."""
import numpy as np
from twonode_exact import Node, phi, _trap_cum


class FastNode(Node):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        g, N = self.g, self.N
        M = N - g + 1
        L = np.zeros((M, N + 1), complex)                    # L[j, l] = g1(t_m, t_m + l h), m = g + j
        for j in range(M):
            m = g + j
            L[j, :N - m + 1] = self.g1p[j, m:]
        self.g1L = L
        self.lagmax = N - (g + np.arange(M))
        del self.g1p
        tol = 1e-13
        am = np.abs(self.alpha).max(0)
        self.ka = am > tol * am.max()                        # modes that carry g1 after the pulse
        bm = np.abs(self.bI)
        self.kb = (bm > tol * bm.max()) & self.mask          # modes that carry I after the pulse
        PA = self.P[:, self.mask] * self.c[self.mask][None, :]
        self.Pc = PA
        rm = np.abs(self.ell) * np.abs(PA).max(1)
        self.kr = rm > tol * rm.max()


def X_ordered_v(A, B, Ts):
    h, g, N, tk, t0 = A.h, A.g, A.N, A.tk, A.t0
    mm = np.arange(g, N + 1); tm = tk[mm]
    FB = _trap_cum(B.I, h)
    tend = np.minimum(tm[:, None] + Ts[None, :], t0)
    inner = np.interp(tend, tk, FB) - FB[mm][:, None]
    U = np.maximum(tm[:, None] + Ts[None, :] - t0, 0.0)
    lb = B.lam[B.kb]; bb = B.bI[B.kb]
    inner = inner + np.real((bb[None, None, :] * phi(lb[None, None, :], U[:, :, None])).sum(-1))
    r1 = ((A.w[mm] * A.I[mm])[:, None] * inner).sum(0)
    la = A.lam[A.kb]; aa = A.bI[A.kb]
    cl = (aa[:, None] * (-1.0 / (la[:, None] + lb[None, :]))).sum(0)
    r2 = np.real((bb * cl)[None, :] * phi(lb[None, :], Ts[:, None])).sum(-1)
    return r1 + r2


def N_int_v(A, B, Ts, chunk=128):
    h, g, N, tk, t0 = A.h, A.g, A.N, A.tk, A.t0
    mm = np.arange(g, N + 1); tm = tk[mm]; wm = A.w[mm]
    cum = _trap_cum(np.real(A.g1L * B.g1L.conj()), h)    # (M, N+1)
    lT = Ts / h
    lag_c = np.minimum(lT[None, :], A.lagmax[:, None])     # (M, nT) in steps
    i0 = np.minimum(np.floor(lag_c).astype(int), np.maximum(A.lagmax[:, None] - 1, 0))
    fr = lag_c - i0
    rows = np.arange(len(mm))[:, None]
    i1 = np.minimum(i0 + 1, N)
    inner = cum[rows, i0] + fr * (cum[rows, i1] - cum[rows, i0])
    inner = np.where(A.lagmax[:, None] == 0, 0.0, inner)
    ka, kb = A.ka, B.ka
    nu = A.lam[ka][:, None] + B.lam[kb].conj()[None, :]
    U = np.maximum(tm[:, None] + Ts[None, :] - t0, 0.0)    # (M, nT)
    tail = np.zeros_like(inner)
    for s in range(0, len(mm), chunk):
        ab = A.alpha[s:s + chunk][:, ka][:, :, None] * B.alpha[s:s + chunk][:, kb].conj()[:, None, :]   # (c, ka, kb)
        ph = phi(nu[None, None], U[s:s + chunk][:, :, None, None])                                      # (c, nT, ka, kb)
        tail[s:s + chunk] = np.real((ab[:, None] * ph).sum((-2, -1)))
    r1 = (wm[:, None] * (inner + tail)).sum(0)
    ja, jb = A.mask, B.mask
    S = -1.0 / (A.lam[ja][:, None] + B.lam[jb].conj()[None, :])
    Mkl = A.Pc @ S @ B.Pc.conj().T
    kr_a, kr_b = A.kr, B.kr
    lamAB = A.lam[kr_a][:, None] + B.lam[kr_b].conj()[None, :]
    coef = A.ell[kr_a][:, None] * B.ell[kr_b].conj()[None, :] * Mkl[np.ix_(kr_a, kr_b)]
    r2 = np.real((coef[None] * phi(lamAB[None], Ts[:, None, None])).sum((-2, -1)))
    return r1 + r2


def pair_v(A, B, Ts):
    X = X_ordered_v(A, B, Ts) + X_ordered_v(B, A, Ts)
    Pr = 0.5 * (A.N2 + B.N2) + 0.5 * X
    return Pr, Pr - N_int_v(A, B, Ts)
