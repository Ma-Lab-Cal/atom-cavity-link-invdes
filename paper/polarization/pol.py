"""Polarization impurity of the excitation pulse (Supplement 1, Section S7).

The 120-ps pulse is 3.7 GHz wide, so F'=2 and F'=1 (267 and 424 MHz below F'=3) are inside its spectrum and only the
sigma+ purity of the pulse keeps the bright atom |F=2,mF=2> on the cycling transition. Here the pulse propagates at an
angle theta to the quantization axis z (a misaligned bias field or beam), so that its field at the atom has the
spherical components eps_+ = (1 + cos theta)/2, eps_0 = -sin theta/sqrt2, eps_- = (1 - cos theta)/2 (|eps_0|^2 = 1.5e-4
at 1 degree).

Atom: all 24 hyperfine levels of the 87Rb D2 line (5S1/2 F=1,2 and 5P3/2 F'=0..3), dipole matrix elements from the
uncoupled |mJ, mI> basis (relative signs included), energies in the frame of the carrier (= cavity) frequency, optional
bias field B along z (Zeeman shifts; carrier and cavity stay on the shifted cycling line). Free space: the three
polarization channels, total rate gamma for every excited state. Cavity (bad-cavity limit, adiabatically eliminated):
every sigma+ transition couples with the strength of the cooperativity C defined on the cycling transition, times the
Lorentzian response 1/(1 - 2 i omega/kappa) at the transition's detuning omega from the cavity; pi transitions are not
cavity-coupled. Two conventions:
  sigma_minus=False  the paper's model (Sections S3, S7): the cavity couples sigma+ transitions only;
  sigma_minus=True   the mode is linearly polarized along y at the atom, so it also couples every sigma- transition
                     with |E_sigma-| = |E_sigma+|. The cavity then links |3',3'> and |3',1> through |2,2> + photon,
                     and the cycling transition is not closed unless a bias field splits the two (not used in the
                     paper).
Pulse: Gaussian, intensity FWHM 120 ps, area pi on the cycling transition, detectors open 216.2 ps after its peak.

Outputs per (C, kappa): for the bright atom, the detected photons after the gate split by the ground state that each
photon leaves the atom in; ell = fraction of those photons that leave it outside |2,2> (a heralded photon whose atom
is in the wrong state: a population error, fidelity 0 for that branch). For the dark atom |F=1,mF=1>: the no-jump
survival s, as in Section S2. Over a design's cloud, ell is weighted with the coincidences of the reduced model at the
design's target window; a two-click herald contains two detected photons, so the fidelity falls by about 2 <ell>.

Checks: in the paper's convention at theta = 0 the bright atom has ell = 0 and the dark atom reproduces
barrett_kok.DarkNode (explicit cavity); the sigma- leak agrees with an explicit-cavity five-level model (1.12 % vs
1.14 % of bright atoms outside |2,2> at C = 1.24, kappa/2pi = 246 GHz).

    python pol.py            # -> pol.json, printed table
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from sympy import Rational, S
from sympy.physics.quantum.cg import CG

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from atomcavity.barrett_kok import DarkNode, _int_expm, _superop  # noqa: E402
from atomcavity.master_equation import GAMMA, gate_time, omega  # noqa: E402

HERE = Path(__file__).resolve().parent
TP = 120e-12
T_G = gate_time('3sigma_field', TP)
TWO_PI = 2 * math.pi
HFS_G = TWO_PI * 6.834682611e9                          # F=2 - F=1
E_HFS = {3: 0.0, 2: -TWO_PI * 266.650e6}                # 5P3/2, relative to F'=3 (Steck)
E_HFS[1] = E_HFS[2] - TWO_PI * 156.947e6
E_HFS[0] = E_HFS[1] - TWO_PI * 72.218e6
U_LONG = 2e-6                                           # all excitations have decayed


# ── levels and dipole operators ─────────────────────────────────────────────────────────────────────────────────
GROUND = [(F, m) for F in (1, 2) for m in range(-F, F + 1)]
EXCITED = [(F, m) for F in (0, 1, 2, 3) for m in range(-F, F + 1)]
LEVELS = [('g',) + x for x in GROUND] + [('e',) + x for x in EXCITED]
IDX = {lv: i for i, lv in enumerate(LEVELS)}
N = len(LEVELS)                                         # 24
NG = len(GROUND)


def _coupled(J, I=Rational(3, 2)):
    """|F m> in the uncoupled |mJ, mI> basis (rows: uncoupled, columns: coupled)."""
    mJs = [J - k for k in range(int(2 * J) + 1)]
    mIs = [I - k for k in range(int(2 * I) + 1)]
    unc = [(a, b) for a in mJs for b in mIs]
    Fs = range(int(abs(J - I)), int(J + I) + 1)
    cpl = [(F, m) for F in Fs for m in range(-F, F + 1)]
    U = np.zeros((len(unc), len(cpl)))
    for c, (F, m) in enumerate(cpl):
        for r, (a, b) in enumerate(unc):
            if a + b == m:
                U[r, c] = float(CG(J, a, I, b, S(F), S(m)).doit())
    return unc, cpl, U


def dipole_ops():
    """D[q] (N x N): <e| d_q |g> |e><g| (absorption part), normalized to the cycling |2,2> -> |3',3'> element."""
    Jg, Je = Rational(1, 2), Rational(3, 2)
    ung, cpg, Ug = _coupled(Jg)
    une, cpe, Ue = _coupled(Je)
    D = {}
    for q in (-1, 0, 1):
        d = np.zeros((len(une), len(ung)))                       # electronic d_q in the uncoupled basis
        for r, (a2, b2) in enumerate(une):
            for c, (a1, b1) in enumerate(ung):
                if b1 == b2 and a2 == a1 + q:
                    d[r, c] = float(CG(Jg, a1, 1, q, Je, a2).doit())
        blk = Ue.T @ d @ Ug                                      # excited (coupled) x ground (coupled)
        M = np.zeros((N, N))
        for ie, e in enumerate(cpe):
            for ig, g in enumerate(cpg):
                M[IDX[('e',) + e], IDX[('g',) + g]] = blk[ie, ig]
        D[q] = M
    cyc = D[1][IDX[('e', 3, 3)], IDX[('g', 2, 2)]]
    return {q: M / cyc for q, M in D.items()}


D = dipole_ops()
ENERGY = np.zeros(N)                                             # rad/s, frame: F=1 at 0, excited shifted by the carrier
for (F, m) in GROUND:
    ENERGY[IDX[('g', F, m)]] = HFS_G if F == 2 else 0.0
for (F, m) in EXCITED:
    ENERGY[IDX[('e', F, m)]] = HFS_G + E_HFS[F]
MU_B = TWO_PI * 1.39962e6                                       # rad/s per gauss
G_F = {('g', 1): -0.5, ('g', 2): 0.5, ('e', 0): 0.0, ('e', 1): 2 / 3, ('e', 2): 2 / 3, ('e', 3): 2 / 3}


def energies(B=0.0):
    """Level energies (rad/s) with a bias field B (gauss) along z; the carrier and the cavity stay resonant with the
    shifted cycling transition |2,2> -> |3',3'>."""
    E = ENERGY + np.array([G_F[(k, F)] * m * MU_B * B for (k, F, m) in LEVELS])
    E[NG:] -= (G_F[('e', 3)] * 3 - G_F[('g', 2)] * 2) * MU_B * B
    return E


def check_strengths():
    """Total strength of every excited state = 1 (all decay at gamma) and the line strengths the paper quotes."""
    tot = sum(D[q] ** 2 for q in (-1, 0, 1)).sum(axis=1)[NG:]
    s = lambda q, e, g: D[q][IDX[('e',) + e], IDX[('g',) + g]] ** 2
    return dict(total_min=float(tot.min()), total_max=float(tot.max()),
                d_22p=s(1, (2, 2), (1, 1)), m_22p=s(1, (2, 2), (2, 1)), u_22p=s(0, (2, 2), (2, 2)),
                m_32=s(1, (3, 2), (2, 1)), u_32=s(0, (3, 2), (2, 2)),
                pi_from_u={f"{F}'": s(0, (F, 2), (2, 2)) for F in (2, 3)},
                sm_from_u={f"{F}'": s(-1, (F, 1), (2, 2)) for F in (1, 2, 3)})


def eps(theta):
    """Spherical components (q = -1, 0, +1) of sigma+ light whose propagation axis is tilted by theta from z."""
    e = -np.array([math.cos(theta), 1j, -math.sin(theta)]) / math.sqrt(2)   # rotated -(x + i y)/sqrt2
    basis = {1: -np.array([1, 1j, 0]) / math.sqrt(2), 0: np.array([0, 0, 1.0]), -1: np.array([1, -1j, 0]) / math.sqrt(2)}
    return {q: complex(np.vdot(b, e)) for q, b in basis.items()}


# ── one atom ────────────────────────────────────────────────────────────────────────────────────────────────────
class Atom:
    """Density matrix of the 24-level atom through the pulse and after it, for cooperativity C and linewidth kappa."""

    def __init__(self, C, kappa, pol, nstep=1920, sigma_minus=False, B=0.0):
        En = energies(B)
        H0 = np.diag(En).astype(complex)
        Hd = sum(pol[q] * D[q] for q in (-1, 0, 1)).astype(complex)
        Hd = 0.5 * (Hd + Hd.conj().T)                          # times Omega(t)
        lor = 1.0 / (1.0 - 2j * (En[:, None] - En[None, :]) / kappa)
        Xc = ((D[1] + (D[-1] if sigma_minus else 0.0)) * lor).astype(complex)   # cavity legs
        Lcav = math.sqrt(C * GAMMA) * Xc.conj().T              # |g><e| jumps into the cavity
        Lfree = [math.sqrt(GAMMA) * D[q].T.astype(complex) for q in (-1, 0, 1)]
        self.Lcav = Lcav
        L0 = _superop(H0, [Lcav] + Lfree)
        L1 = _superop(Hd, [])
        self.L0, self.L1 = L0, L1
        self.Heff = H0 - 0.5j * sum(J.conj().T @ J for J in [Lcav] + Lfree)
        self.Hd = Hd
        ts = -4 * TP
        g = int(round(nstep * (T_G - ts) / (8 * TP)))
        h = (T_G - ts) / g
        self.t = ts + h * np.arange(nstep + 1)
        self.h, self.ig, self.te = h, g, self.t[-1]
        # detected-photon density with the atom left in ground state k: Tr[Lcav^dag P_k Lcav rho]
        self.obs = []
        for k in range(NG):
            P = np.zeros((N, N), complex); P[k, k] = 1.0
            A = Lcav.conj().T @ P @ Lcav
            self.obs.append(A.reshape(-1, order='F').conj())
        self.obs = np.array(self.obs)

    def run(self, i0):
        """Detected photons after the gate (per final ground state) from the initial level i0; populations at the end."""
        Om = lambda tt: float(omega(np.asarray(tt), TP))
        r0 = np.zeros((N, N), complex); r0[i0, i0] = 1.0
        f = lambda tt, y: (self.L0 + Om(tt) * self.L1) @ y
        sol = solve_ivp(f, (self.t[0], self.t[-1]), r0.reshape(-1, order='F'), t_eval=self.t, method='DOP853',
                        rtol=1e-10, atol=1e-13)
        r = sol.y.T
        dens = np.real(r @ self.obs.T)                          # (time, NG)
        seg = dens[self.ig:]
        pulse = self.h * (seg.sum(0) - 0.5 * seg[0] - 0.5 * seg[-1])
        I, E = _int_expm(self.L0, U_LONG)
        post = np.real(self.obs @ (I @ r[-1]))
        rho_inf = (E @ r[-1]).reshape(N, N, order='F')
        return pulse + post, np.real(np.diag(rho_inf))

    def survival(self, i0):
        """No-jump probability of staying in level i0 (the dark atom's s)."""
        Om = lambda tt: float(omega(np.asarray(tt), TP))
        p0 = np.zeros(N, complex); p0[i0] = 1.0
        f = lambda tt, y: -1j * (self.Heff + Om(tt) * self.Hd) @ y
        sol = solve_ivp(f, (self.t[0], self.t[-1]), p0, method='DOP853', rtol=1e-11, atol=1e-14)
        return abs(sol.y[i0, -1]) ** 2


def bright(C, kappa, theta, **kw):
    a = Atom(C, kappa, eps(theta), **kw)
    n, pops = a.run(IDX[('g', 2, 2)])
    tot = n.sum()
    good = n[IDX[('g', 2, 2)]]
    by = {f'{F},{m}': float(n[IDX[("g", F, m)]] / tot) for (F, m) in GROUND if (F, m) != (2, 2)}
    return dict(n_det=float(tot), ell=float(1 - good / tot), by_state=by, end_pops_out=float(1 - pops[IDX[('g', 2, 2)]]))


def dark(C, kappa, theta, **kw):
    a = Atom(C, kappa, eps(theta), **kw)
    i0 = IDX[('g', 1, 1)]
    n, pops = a.run(i0)
    return dict(one_minus_s=float(1 - a.survival(i0)), n_det=float(n.sum()), U=float(pops[IDX[('g', 2, 2)]]),
                W=float(pops[IDX[('g', 2, 1)]]))


# ── over a design's cloud ───────────────────────────────────────────────────────────────────────────────────────
def design_clouds():
    """(name, Cb, wb, kappa, target window) for the designs A-F (the objective's own cloud bins; windows from hs.json)."""
    sys.path.insert(0, str(HERE.parent))
    sys.path.insert(0, str(HERE.parent / 'rule'))
    from registry import DES, dump  # noqa: E402
    from rule import cloud  # noqa: E402
    hs = json.loads((HERE.parent / 'hs.json').read_text())['designs']
    out = []
    for n in DES:
        h = hs[n]
        t = h['R_at'][str(h['target'])] if h['kind'] == 'V' else h['V_at'][f"{h['target']:.0e}"]
        d = dump(n)
        prep = cloud(d)
        out.append((n, prep[0].numpy(), prep[1].numpy(), float(d['kappa']), t['T_w_ns'] * 1e-9))
    return out


def pair_weights(Cb, wb, T):
    """Share of the reference coincidences (reduced model, gate included) that involve a photon of bin i."""
    G = GAMMA * (1 + Cb)
    eta = Cb / (1 + Cb)
    Gi, Gj = G[:, None], G[None, :]
    Gs = Gi + Gj
    P = np.exp(-Gs * T_G) * (1 - (Gi * np.exp(-Gj * T) + Gj * np.exp(-Gi * T)) / Gs)
    W = (wb * eta)[:, None] * (wb * eta)[None, :] * P
    m = W.sum(1)
    return m / m.sum()


def on_cloud(fn, Cb, wb, T, npts=9):
    """Coincidence-weighted mean of fn(C) over the cloud, fn interpolated in ln C between npts evaluations."""
    m = pair_weights(Cb, wb, T)
    sel = m > 1e-4 * m.max()
    lC = np.log(Cb[sel])
    grid = np.linspace(lC.min(), lC.max(), npts)
    vals = np.array([fn(math.exp(x)) for x in grid])
    v = np.interp(np.log(Cb), grid, vals)
    return float((m * v).sum() / m.sum()), [float(vals.min()), float(vals.max())]


def main():
    out = dict(strengths=check_strengths(), eps_1deg={str(q): abs(v) ** 2 for q, v in eps(math.radians(1)).items()})
    print('line strengths', out['strengths'])
    print('|eps_q|^2 at 1 deg', out['eps_1deg'])
    # checks at theta = 0 in the paper's convention: no leak; the dark atom against the explicit-cavity six-level model
    chk = []
    for C, kap in ((1.24, TWO_PI * 246.2e9), (9.83, TWO_PI * 17.2e9)):
        dn = DarkNode(C, kap, 1.0, eta_fib=1.0, tp=TP, t_gate=T_G, nstep=1280, nf=3)
        mine = dark(C, kap, 0.0)
        chk.append(dict(C=C, kappa_GHz=kap / TWO_PI / 1e9, s_ref=1 - dn.s, s_mine=mine['one_minus_s'], U_ref=dn.U,
                        U_mine=mine['U'], W_ref=dn.W, W_mine=mine['W'], ell0=bright(C, kap, 0.0)['ell']))
        print('check', chk[-1])
    out['check'] = chk
    th = math.radians(1.0)
    out['misalign_1deg'], out['sigma_minus_cavity'] = {}, {}
    for name, Cb, wb, kap, T in design_clouds():
        ell, rng = on_cloud(lambda C: bright(C, kap, th)['ell'], Cb, wb, T)
        ds, _ = on_cloud(lambda C: dark(C, kap, th)['one_minus_s'] - dark(C, kap, 0.0)['one_minus_s'], Cb, wb, T,
                         npts=3)
        r = dict(kappa_GHz=kap / TWO_PI / 1e9, ell=ell, dF=-2 * ell, ell_range=rng, d_one_minus_s=ds)
        out['misalign_1deg'][name] = r
        print('1 deg', name, r)
        sm = {}
        for B in (0.0, 100.0, 300.0):
            e, rg = on_cloud(lambda C: bright(C, kap, 0.0, sigma_minus=True, B=B)['ell'], Cb, wb, T)
            sm[f'{B:g}G'] = dict(ell=e, dF=-2 * e, ell_range=rg)
        out['sigma_minus_cavity'][name] = sm
        print('sigma- cavity', name, sm)
    # leak per unit power of pi and of sigma- light (paper's convention), at A's linewidth
    sens = {}
    for lab, pol in (('pi', {1: math.sqrt(1 - 1e-3), 0: math.sqrt(1e-3), -1: 0.0}),
                     ('sigma-', {1: math.sqrt(1 - 1e-3), 0: 0.0, -1: math.sqrt(1e-3)})):
        for C in (1.0, 5.0):
            a = Atom(C, TWO_PI * 246.2e9, pol)
            n, _ = a.run(IDX[('g', 2, 2)])
            sens[f'{lab}_C{C:g}'] = float((1 - n[IDX[('g', 2, 2)]] / n.sum()) / 1e-3)
    out['ell_per_unit_power'] = sens
    print('ell per unit power', sens)
    (HERE / 'pol.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
