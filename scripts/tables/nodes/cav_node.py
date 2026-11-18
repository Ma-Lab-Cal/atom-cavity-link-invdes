"""One driven node with gated detection: the expected detection count N1, and the expected number of detection pairs
N2(T) with |t2 - t1| <= T (both after the gate), for the explicit atom + cavity model (Fock 0..nfock-1) and for the
bad-cavity atom. Post-pulse propagation through the eigen-decomposition of the (time-independent) Liouvillian."""
import os, sys, math, numpy as np
from scipy.linalg import expm, eig, solve
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
from atomcavity.master_equation import omega, spre, spost, D, jump, GAMMA, gate_sigma


def _ops(C, kappa, explicit, beta, eta, nfock):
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
    Hd = 0.5 * (s + s.conj().T)
    return L0, -1j * (spre(Hd) - spost(Hd)), jump(J), (J.conj().T @ J).T.reshape(-1, order='F'), s.shape[0]


def node(C, kappa, Ts, explicit=True, tp=80e-12, beta=1.0, eta=0.99, nstep=2000, nfock=3):
    """(N1, N2(Ts)) for one node."""
    Ts = np.asarray(Ts, float)
    L0, Lh, MJ, trn, dim = _ops(C, kappa, explicit, beta, eta, nfock)
    tg = gate_sigma(tp)
    ts = -4 * tp
    if tg <= ts:                                                         # ungated: count from the grid start
        g, h = 0, 8 * tp / nstep
    else:
        g = int(round(nstep * (tg - ts) / (8 * tp))); h = (tg - ts) / g
    N = nstep
    t0 = ts + N * h; tk = ts + h * np.arange(N + 1)
    Gs = [expm((L0 + omega(tk[k] + h / 2, tp) * Lh) * h) for k in range(N)]
    r = np.zeros(dim * dim, complex); r[0] = 1.0
    R = [r]
    for k in range(N):
        R.append(Gs[k] @ R[-1])
    R = np.array(R)
    # post-pulse: L0 = V diag(lam) V^-1; int_0^tau e^{L0 s} ds = V diag(phi(lam, tau)) V^-1
    lam, V = eig(L0)
    Vi = np.linalg.inv(V)
    rowV = trn @ V                                                       # (n,)

    def phi(tau):                                                        # (len(tau), n)
        tau = np.atleast_1d(tau)[:, None]
        small = np.abs(lam)[None, :] * tau < 1e-8
        with np.errstate(over='ignore', invalid='ignore'):
            val = np.where(small, tau + 0.5 * lam[None, :] * tau ** 2, np.expm1(lam[None, :] * tau) / np.where(small, 1, lam[None, :]))
        return val

    TAU_INF = 50e-6
    phi_inf = phi(TAU_INF)[0]
    w = np.full(N + 1, h); w[0] = w[-1] = h / 2; w[:g] = 0.0; w[g] = h / 2
    rate = np.real(R @ trn)
    N1 = float((rate * w).sum() + np.real(rowV @ (phi_inf * (Vi @ R[-1]))))
    N2 = np.zeros(len(Ts))
    for m in range(g, N + 1):
        if w[m] == 0:
            continue
        X = MJ @ R[m]
        cum = np.zeros(N - m + 1); cur = np.real(trn @ X)
        for k in range(m, N):
            X = Gs[k] @ X; nxt = np.real(trn @ X); cum[k - m + 1] = cum[k - m] + 0.5 * h * (cur + nxt); cur = nxt
        lag = tk[m:] - tk[m]
        inside = Ts <= lag[-1]
        acc = np.where(inside, np.interp(Ts, lag, cum), cum[-1])
        rest = Ts - lag[-1]
        cX = Vi @ X
        if (~inside).any():
            acc[~inside] += np.real(phi(rest[~inside]) @ (rowV * cX))
        N2 += w[m] * acc
    # both detections after the pulse
    Y = MJ @ (V @ (phi_inf * (Vi @ R[-1])))
    N2 += np.real(phi(Ts) @ (rowV * (Vi @ Y)))
    return N1, N2


if __name__ == '__main__':
    import time
    from single_node import run
    Ts = np.array([1e-10, 4.3e-10, 2e-9, 3e-8])
    for C in (5.0, 26.0):
        t = time.time(); e1, e2 = node(C, 2 * math.pi * 9.5e9, Ts); t1 = time.time() - t
        old = run(C, 2 * math.pi * 9.5e9, explicit=True, nstep=2000)
        print(f'C={C}: fast N1 {e1:.6f} N2(inf) {e2[-1]:.4e} ({t1:.1f}s)   old N1 {old[0]:.6f} N2 {old[1]:.4e};  N2(T) {np.array2string(e2, precision=3)}')
