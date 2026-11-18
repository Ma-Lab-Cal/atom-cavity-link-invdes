"""Exact two-node HOM coincidences from a driven master equation (two-level cycling atoms, bad-cavity limit).

Each node: |g> = |F=2,mF=2>, |e> = |F'=3,mF'=3>, driven by a resonant Gaussian pi pulse (intensity FWHM t_p),
decaying at Gamma = gamma (1 + C); the detected (waveguide -> fibre) part has rate gamma C beta eta_fib, the rest is
lost. The two detected fields meet on a 50:50 coupler (detectors c, d). P(T) = probability of a coincidence, one
detection at c and one at d with |t1 - t2| <= T, under one of three detection rules:
  'excl' : the attempt has exactly these two detections (a third detection rejects it)
  'first': threshold detectors that register only their first detection (dead time longer than the photon)
  'pairs': expected number of (c, d) detection pairs (all pairs counted)
'ref': the same with the two nodes' photons in orthogonal modes (no interference).
Gated detectors (``t_gate``): detections before t_gate (measured from the pulse peak) are not recorded and do not
count towards any rule; the atoms evolve unconditioned until then. The pulse grid is aligned so that t_gate is a grid
point, which keeps the trapezoid rule second order across the gate.
"""
import math
import numpy as np
from scipy.linalg import expm

GAMMA = 2 * math.pi * 6.0666e6
LN2 = math.log(2)
U_LONG = 20e-6          # horizon for the post-pulse integrals (all decays are complete)


def omega(t, tp):
    """Rabi frequency of a Gaussian pi pulse whose intensity (Omega^2) has FWHM tp."""
    return math.pi / (tp * math.sqrt(math.pi / (2 * LN2))) * np.exp(-2 * LN2 * t ** 2 / tp ** 2)


sm = np.array([[0, 1], [0, 0]], complex)
I2 = np.eye(2, dtype=complex)
A_ = lambda op: np.kron(op, I2)
B_ = lambda op: np.kron(I2, op)


def spre(a): return np.kron(np.eye(a.shape[0]), a)
def spost(b): return np.kron(b.T, np.eye(b.shape[0]))
def sandw(a, b): return np.kron(b.T, a)
def D(J): return sandw(J, J.conj().T) - 0.5 * spre(J.conj().T @ J) - 0.5 * spost(J.conj().T @ J)
def jump(J): return sandw(J, J.conj().T)


def int_expm(L, T):
    """(int_0^T e^{L s} ds, e^{L T})."""
    n = L.shape[0]
    M = np.zeros((2 * n, 2 * n), complex); M[:n, :n] = L; M[:n, n:] = np.eye(n)
    E = expm(M * T)
    return E[:n, n:], E[:n, :n]


def gate_1e(tp):
    """Time after the pulse peak at which the pulse intensity Omega^2 ~ exp(-4 ln2 t^2 / tp^2) has fallen to 1/e."""
    return tp / (2.0 * math.sqrt(LN2))


def gate_sigma(tp, n_sigma=3.0):
    """n_sigma standard deviations of the pulse intensity profile after its peak: the intensity is a Gaussian of
    FWHM tp, so sigma = tp / (2 sqrt(2 ln2))."""
    return float(n_sigma) * tp / (2.0 * math.sqrt(2.0 * LN2))


def gate_time(gate, tp):
    """Opening time of the detector gate after the pulse peak (s). '3sigma': three standard deviations of the pulse
    intensity Omega^2 (gate_sigma, 101.9 ps at tp = 80 ps); '3sigma_field': three standard deviations of the field
    envelope Omega, which is sqrt(2) wider: 3 tp / (2 sqrt(ln2)) (144.1 ps at tp = 80 ps); '<t>ps' (e.g. '300ps'): a
    fixed time t ps, whatever the pulse length."""
    if gate == '3sigma':
        return gate_sigma(tp)
    if gate == '3sigma_field':
        return 3.0 * tp / (2.0 * math.sqrt(LN2))
    if isinstance(gate, str) and gate.endswith('ps'):
        try:
            return float(gate[:-2]) * 1e-12
        except ValueError:
            pass
    raise ValueError(f'unknown gate {gate!r}')


def coincidences(CA, CB, Ts, tp=80e-12, beta=0.955, eta_fib=0.99, phis=(0.0, math.pi), nstep=600, rule='excl',
                 t_gate=None):
    """P_hom(T), P_ref(T) for the windows Ts (s); t_gate (s, from the pulse peak) gates both detectors (None: no
    gate). The relative drive phase must be averaged over four phases (``phis``) for an exact phase average."""
    Ts = np.asarray(Ts, float)
    out = {'hom': np.zeros(len(Ts)), 'ref': np.zeros(len(Ts))}
    ts = -4 * tp
    N = nstep
    if t_gate is None:
        h = 8 * tp / N
        g = 0
    else:
        if not (ts < t_gate < 3 * tp):
            raise ValueError('the gate must open inside the pulse grid (-4 tp, 3 tp)')
        g = int(round(N * (t_gate - ts) / (8 * tp)))          # the gate is grid point g
        h = (t_gate - ts) / g
    t0 = ts + N * h                                           # end of the pulse grid (about 4 tp)
    tk = ts + h * np.arange(N + 1)
    wtr = np.full(N + 1, h); wtr[g] = wtr[-1] = h / 2         # trapezoid over the recorded part [t_gate, t0]
    wtr[:g] = 0.0
    delta = t0 - tk
    GA, GB = GAMMA * (1 + CA), GAMMA * (1 + CB)
    GdA, GdB = GAMMA * CA * beta * eta_fib, GAMMA * CB * beta * eta_fib
    sA, sB = A_(sm), B_(sm)
    L0 = D(math.sqrt(GA) * sA) + D(math.sqrt(GB) * sB)
    Mdet = jump(math.sqrt(GdA) * sA) + jump(math.sqrt(GdB) * sB)
    Jc = (math.sqrt(GdA) * sA + math.sqrt(GdB) * sB) / math.sqrt(2)
    Jd = (math.sqrt(GdA) * sA - math.sqrt(GdB) * sB) / math.sqrt(2)
    MM = {'hom': dict(c=jump(Jc), d=jump(Jd)),
          'ref': dict(c=0.5 * (jump(math.sqrt(GdA) * sA) + jump(math.sqrt(GdB) * sB)))}
    MM['ref']['d'] = MM['ref']['c']
    one = np.eye(4, dtype=complex).reshape(-1, order='F')
    rho0 = np.zeros((4, 4), complex); rho0[0, 0] = 1.0
    for phi in phis:
        Hd = 0.5 * (sA + sA.conj().T) + 0.5 * (np.exp(1j * phi) * sB + np.exp(-1j * phi) * sB.conj().T)
        Lh = -1j * (spre(Hd) - spost(Hd))
        Om = omega(tk[:-1] + h / 2, tp)
        steps = lambda L: [expm((L + Om[k] * Lh) * h) for k in range(N)]
        L1 = L0 if rule == 'pairs' else L0 - Mdet         # before the first recorded detection
        # before the gate nothing is recorded: the atoms evolve unconditioned
        G1 = [expm((L0 + Om[k] * Lh) * h) if k < g else Gk for k, Gk in enumerate(steps(L1))]
        rec = np.arange(N + 1) >= g                       # grid points where a detection is recorded
        r = np.zeros((N + 1, 16), complex); r[0] = rho0.reshape(-1, order='F')
        for k in range(N):
            r[k + 1] = G1[k] @ r[k]
        F1, _ = int_expm(L1, U_LONG)
        R1 = F1 @ r[-1]                                   # int_{t0}^inf r(t) dt (ground part removed by M_x)
        for cfg in ('hom', 'ref'):
            M = MM[cfg]
            tot = np.zeros(len(Ts))
            for x, y in (('c', 'd'), ('d', 'c')):
                Mx, My = M[x], M[y]
                if rule == 'excl':
                    L2, L3 = L0 - Mdet, L0 - Mdet
                elif rule == 'first':
                    L2, L3 = L0 - My, L0
                else:
                    L2, L3 = L0, L0
                # b: probability that nothing after the second detection rejects the attempt
                if rule == 'excl':
                    _, E3 = int_expm(L3, U_LONG)
                    binf = one @ E3
                    G3 = steps(L3)
                    b = np.zeros((N + 1, 16), complex); b[-1] = binf
                    for k in range(N - 1, -1, -1):
                        b[k] = b[k + 1] @ G3[k]
                else:
                    binf = one
                    b = np.tile(one, (N + 1, 1))
                G2 = steps(L2) if rule != 'excl' else G1
                lrow = binf @ My
                # first detection in the pulse: propagate each start through the rest of the pulse
                Y = np.zeros((16, N + 1), complex)
                Q = np.zeros((N + 1, N + 1))
                bMy = b @ My
                for m in range(N + 1):
                    Y[:, m] = (Mx @ r[m]) if rec[m] else 0.0
                    Q[m, :m + 1] = np.real(bMy[m] @ Y[:, :m + 1]) if rec[m] else 0.0
                    if m < N:
                        Y[:, :m + 1] = G2[m] @ Y[:, :m + 1]
                Y0 = Y                                      # states at t0
                kk = np.arange(N + 1)
                Qd = np.zeros((N + 1, N + 1))               # Qd[k, lag] = Q[k + lag, k]
                for k in range(N + 1):
                    Qd[k, :N + 1 - k] = Q[k:, k]
                Ctr = np.zeros((N + 1, N + 1))              # trapezoid of Qd[k, :n+1]
                Ctr[:, 1:] = h * (np.cumsum(Qd, axis=1)[:, 1:] - 0.5 * Qd[:, :1] - 0.5 * Qd[:, 1:])
                # Z_k = int_0^{delta_k} e^{-L2 s} ds Y_k(t0)
                B0, Em = int_expm(-L2, h)
                Z = np.zeros((16, N + 1), complex)
                acc = np.zeros((16, 16), complex)           # sum_{j<n} e^{-L2 j h}
                P = np.eye(16, dtype=complex)
                Sn = [np.zeros((16, 16), complex)]
                for j in range(N):
                    acc = acc + P; P = Em @ P
                    Sn.append(acc.copy())
                for k in range(N + 1):
                    n = N - k
                    Z[:, k] = Sn[n] @ (B0 @ Y0[:, k])
                order = np.argsort(delta)                    # k with delta_k <= T
                cumY = np.cumsum((Y0 * wtr)[:, order], axis=1)
                cumZ = np.cumsum((Z * wtr)[:, order], axis=1)
                ds = delta[order]
                for iT, T in enumerate(Ts):
                    F2, E2 = int_expm(L2, T)
                    regI = np.real(lrow @ F2 @ Mx @ R1)
                    nk = np.searchsorted(ds, T, side='right')
                    regII = 0.0
                    if nk > 0:
                        regII = np.real(lrow @ (F2 @ cumY[:, nk - 1] - E2 @ cumZ[:, nk - 1]))
                    lagmax = T / h
                    nf = np.minimum(int(math.floor(lagmax)), N - kk)
                    frac = lagmax - nf
                    s3 = np.where(nf >= 1, Ctr[kk, np.maximum(nf, 0)], 0.0)
                    ok = (nf < N - kk) & (frac > 0)
                    qa = Qd[kk, np.minimum(nf, N)]; qb = Qd[kk, np.minimum(nf + 1, N)]
                    s3 = s3 + np.where(ok, h * frac * (qa + 0.5 * frac * (qb - qa)), 0.0)
                    reg3 = float((s3 * wtr).sum())
                    tot[iT] += regI + regII + reg3
            out[cfg] += tot / len(phis)
    return out
