"""Barrett-Kok fidelity with the atoms moving between the two rounds (CPU) -> bk_motion.json (Supplement 1, Section S6).

The fidelity relation of Section S6 and the Barrett-Kok model of the code place each atom at the same position in both
rounds. In a Barrett-Kok herald atom A emits in round 1 and atom B in round 2 in one branch, and the reverse in the
other. An atom at r emits the photon a(t) = sqrt(eta(C)) f_C(t) e^{i theta(r)} after the gate (the closed-form two-pole
photon of the objective, eta = beta eta_fib C / (1 + C)), with the phase
    theta(r) = k_L . r - arg g(r)
of the drive at the atom (a sigma+ pulse along the quantization axis z; 'above': k_L = -(2 pi / lambda) z) and of the
complex sigma+ coupling g = d (E_x - i E_y) / sqrt(2) (evaluations v7_phase_*, --dump_gsig; E_x odd and E_y even about
the y = 0 mirror plane). With an atom at r_1 in round 1 and at r_2 in round 2, the coherence of the heralds, averaged
over both nodes, factorizes into one correlation per node:
    K(t_1, t_2) = < sqrt(c_1 c_2 eta_1 eta_2) e^{i (theta_1 - theta_2)} f_1(t_1) f_2(t_2)^* >,
    F = (1/2) [1 + int_W |K|^2 / int_W n_1(t_1) n_2(t_2)],     n_r(t) = < eta_r |f_r(t)|^2 >,
with c = (1 - q) s the which-path weight of the objective and W the accepted detection times: the delay window
|t_1 - t_2| <= T of Vbar ('delay', at the target window T* of Table S2) or the windows [t_g, t_g + T] of the
Barrett-Kok model ('fixed', at its window T_bk of Table S2). For r_2 = r_1 the delay form is (1 + Vbar)/2 of the
closed-form photons. The motion changes F by dF(dt) = F(dt) - F(0); the finite-pulse corrections and the population
errors are those of the static models, so dF is added to (1 + Vbar)/2 and to the Barrett-Kok F of Table S2.

The atoms move classically in the simulated tweezer potential U = -alpha I (the trap stays on between the rounds),
from the Boltzmann cloud of the runs with Maxwell-Boltzmann velocities, by velocity Verlet ('trap'), or fly freely
('free', trap off). 'inf' is the limit of independent positions in the two rounds. f is interpolated linearly in
ln C between K nodes and the double integrals are trapezoid sums on a time grid from the gate.

    python scripts/fetch_data.py --only phase   # the dumps data/runs/v7_phase_*/v5_it000.pt (from the repository root)
    python bk_motion.py [devices]     # -> bk_motion.json (devices: A-F and the hand-tuned baselines k<k>)
    python bk_motion.py --table       # rows of Table S3
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'rule'))
import registry  # noqa: E402
from atomcavity.constants import GAMMA_RB  # noqa: E402
from atomcavity.objective import em1  # noqa: E402
from atomcavity.objective_v6 import tricubic, tricubic_even_y  # noqa: E402
from rule import o  # noqa: E402
from sens import boltzmann  # noqa: E402

KB, M_RB = 1.380649e-23, 86.909180527 * 1.66053906660e-27
K_L = 2 * math.pi * 384.2304844685e12 / 299792458.0 * 1e-6            # D2 wave number, rad/um
DELAYS_NS = (0, 25, 50, 100, 200, 300, 500, 1000, 2000)
DT_VERLET_S = 1e-9
N_NODES, DT_GRID_S, T_GRID_S = 120, 25e-12, 125e-9
DRIVE = {'above': -1.0, 'below': 1.0, 'none': 0.0}
GAM = float(GAMMA_RB)
DEVICES = tuple(registry.DES) + tuple(sorted({registry.partner(n) for n in registry.DES}, key=lambda h: -int(h[1:])))


def load(name):
    """The evaluation of a device with the complex coupling (v7_phase_<name>), checked against the paper's dump."""
    d = registry.tload(registry.RUNS / f'v7_phase_{name}' / 'v5_it000.pt')
    ref = registry.dump(name)
    dC = float((torch.as_tensor(d['C']) - torch.as_tensor(ref['C'])).abs().max() / torch.as_tensor(ref['C']).max())
    Cg = 4 * torch.as_tensor(d['g_sig']).abs() ** 2 / (float(d['kappa']) * GAM)
    dg = float((Cg - torch.as_tensor(d['C'])).abs().max() / torch.as_tensor(d['C']).max())
    E = torch.as_tensor(d['E_box'])
    wall = float(E[[0, 2], :, 0].abs().max() / E[1].abs().max())       # E_x, E_z on the y = 0 plane (electric wall)
    chk = dict(dC_vs_paper=dC, dkappa=float(d['kappa']) / float(ref['kappa']) - 1, dbeta=float(d['beta'] - ref['beta']),
               dC_from_g=dg, Ex_Ez_on_wall=wall)
    return d, chk


def coupling(d):
    """g(r) (complex) at points (n, 3), from the box components with their parities about y = 0, Catmull-Rom."""
    E = torch.as_tensor(d['E_box'])
    Ex = torch.cat([-torch.flip(E[0][:, 1:], [1]), E[0]], 1)
    Ey = torch.cat([torch.flip(E[1][:, 1:], [1]), E[1]], 1)
    g = (Ex - 1j * Ey) / math.sqrt(2.0)
    X, Y, Z = [torch.as_tensor(c).double() for c in d['coords']]
    ax = (X, torch.cat([-torch.flip(Y[1:], [0]), Y]), Z)
    gr, gi = g.real.contiguous().double(), g.imag.contiguous().double()
    return lambda p: tricubic(gr, ax, p) + 1j * tricubic(gi, ax, p)


def trajectories(tw, pos, T_uK, delays_ns, seed=0, free=False):
    """{delay: positions (n, 3) um} from pos with Maxwell-Boltzmann velocities at T_uK, in the tweezer potential
    (velocity Verlet) or in free flight, and the rms relative energy change kT units (trap)."""
    I = torch.as_tensor(tw['I']).double()
    axes = [torch.as_tensor(np.asarray(a)).double() for a in tw['axes']]
    al = float(tw['alpha_uK'])
    v = torch.as_tensor(np.random.default_rng(seed).standard_normal(pos.shape)) * math.sqrt(KB * T_uK * 1e-6 / M_RB)
    x = pos.clone()
    out = {0: pos.clone()}
    if free:
        return {t: pos + v * t * 1e-9 * 1e6 for t in delays_ns}, 0.0

    def acc(x):
        x = x.detach().requires_grad_(True)
        Iv = tricubic(I, axes, x)
        gI, = torch.autograd.grad(Iv.sum(), x)
        return al * KB * gI / M_RB, Iv.detach()                       # m/s^2 (gradient per um)

    def energy(x, v, Iv):
        return (0.5 * M_RB * (v * v).sum(-1) - al * 1e-6 * KB * Iv) / (KB * T_uK * 1e-6)

    a, Iv = acc(x)
    e0 = energy(x, v, Iv)
    steps = {int(round(t * 1e-9 / DT_VERLET_S)): t for t in delays_ns if t}
    for s in range(1, max(steps) + 1):
        vh = v + 0.5 * DT_VERLET_S * a
        x = x + vh * DT_VERLET_S * 1e6
        a, Iv = acc(x)
        v = vh + 0.5 * DT_VERLET_S * a
        if s in steps:
            out[steps[s]] = x.clone()
    return out, float(((energy(x, v, Iv) - e0) ** 2).mean().sqrt())


class Photons:
    """The objective's closed-form photons f_C(t) on K nodes in ln C, on a time grid from the gate."""

    def __init__(self, beta, kappa):
        self.lo, self.hi = float(o.P['lnC_lo']), float(o.P['lnC_hi'])
        self.dl = (self.hi - self.lo) / (N_NODES - 1)
        C = torch.exp(torch.linspace(self.lo, self.hi, N_NODES, dtype=torch.float64))
        g = torch.sqrt(C * kappa * GAM / 4.0)
        b = 0.5 * (GAM + kappa)
        disc2 = b * b - 4.0 * (0.25 * GAM * kappa + g * g)
        disc = torch.sqrt(torch.complex(disc2, torch.zeros_like(disc2)))
        u = torch.stack([0.5 * (-b + disc), 0.5 * (-b - disc)], -1)
        sig = torch.tensor([1.0, -1.0], dtype=torch.float64)
        Z = (-(sig[:, None] * sig[None, :]) / (u[:, :, None] + u.conj()[:, None, :])).real.sum((-2, -1))
        U = (sig[None, :] / torch.sqrt(Z)[:, None]).to(u.dtype) * torch.exp(u * o.t_gate)
        self.t = torch.arange(0.0, T_GRID_S + 0.5 * DT_GRID_S, DT_GRID_S, dtype=torch.float64)
        self.F = (U[None] * torch.exp(u[None] * self.t[:, None, None])).sum(-1)      # (Nt, K)
        w = torch.full_like(self.t, DT_GRID_S)
        w[0] = w[-1] = 0.5 * DT_GRID_S
        self.wt = w
        self.beta, self.kappa = float(beta), float(kappa)

    def per_atom(self, C):
        """eta and c = (1 - q) s of each atom"""
        Cc = C.clamp(min=math.exp(self.lo), max=math.exp(self.hi))
        eta = self.beta * Cc / (1 + Cc) * float(o.P['eta_fib'])
        c = (1 - o.hidden(Cc, self.kappa)) * o.dark(Cc, self.kappa)
        return eta, c

    def assign(self, C):
        t = ((torch.log(C.clamp(min=math.exp(self.lo), max=math.exp(self.hi))) - self.lo) / self.dl)
        t = t.clamp(0.0, N_NODES - 1 - 1e-9)
        i0 = t.floor().long().clamp(0, N_NODES - 2)
        fr = t - i0.double()
        return i0, fr

    def pair_matrix(self, C1, C2, m):
        """sum_n m_n lambda_a(C1_n) lambda_b(C2_n) (K, K)"""
        i, fi = self.assign(C1)
        j, fj = self.assign(C2)
        M = torch.zeros(N_NODES * N_NODES, dtype=torch.complex128)
        for di, wi in ((0, 1 - fi), (1, fi)):
            for dj, wj in ((0, 1 - fj), (1, fj)):
                M.index_add_(0, (i + di) * N_NODES + (j + dj), (m * wi * wj).to(torch.complex128))
        return M.reshape(N_NODES, N_NODES)

    def density(self, C, w):
        eta, _ = self.per_atom(C)
        N = self.pair_matrix(C, C, w * eta)
        return ((self.F @ N) * self.F.conj()).sum(1).real                 # n(t)


_LAG = {}


def window_sums(G, wt, nt_T):
    """int over the delay window |t1 - t2| <= T and over [0, T]^2 of G (Nt, Nt) with trapezoid weights, for the window
    lengths T = nt_T grid steps (float, interpolated)"""
    Gw = (G * wt[:, None] * wt[None, :]).numpy()
    n = Gw.shape[0]
    if n not in _LAG:
        _LAG[n] = (np.arange(n)[:, None] - np.arange(n)[None, :]).ravel() + n - 1
    diag = np.bincount(_LAG[n], weights=Gw.ravel(), minlength=2 * n - 1)
    cum = np.cumsum(diag[n - 1:]) + np.concatenate([[0.0], np.cumsum(diag[:n - 1][::-1])])   # |lag| <= k
    box = np.cumsum(np.cumsum(Gw, 0), 1)
    box_d = np.diag(box)
    out = []
    for x in nt_T:
        k0 = min(int(math.floor(x)), n - 2)
        f = x - k0
        out.append(((1 - f) * cum[k0] + f * cum[k0 + 1], (1 - f) * box_d[k0] + f * box_d[k0 + 1]))
    return out


def fidelity(ph, C1, C2, th1, th2, w, nt_T):
    """F (delay, fixed) at each window of nt_T for atoms at C1 (round 1), C2 (round 2) with phases th1, th2"""
    e1, c1 = ph.per_atom(C1)
    e2, c2 = ph.per_atom(C2)
    m = w * torch.sqrt(c1 * c2 * e1 * e2) * torch.exp(1j * (th1 - th2))
    M = ph.pair_matrix(C1, C2, m)
    K = ph.F @ M @ ph.F.conj().T
    n1, n2 = ph.density(C1, w), ph.density(C2, w)
    num = window_sums(K.abs() ** 2, ph.wt, nt_T)
    den = window_sums(0.5 * (n1[:, None] * n2[None, :] + n2[:, None] * n1[None, :]), ph.wt, nt_T)
    return [(0.5 * (1 + a / c), 0.5 * (1 + b / e)) for (a, b), (c, e) in zip(num, den)]


def fidelity_inf(ph, C, th, w, nt_T):
    """F for independent positions in the two rounds (K = A(t1) A(t2)^*)"""
    eta, c = ph.per_atom(C)
    i, fi = ph.assign(C)
    a = torch.zeros(N_NODES, dtype=torch.complex128)
    m = (w * torch.sqrt(c * eta)).to(torch.complex128) * torch.exp(1j * th)
    a.index_add_(0, i, m * (1 - fi)).index_add_(0, i + 1, m * fi)
    A = ph.F @ a
    K = A[:, None] * A.conj()[None, :]
    n = ph.density(C, w)
    num = window_sums(K.abs() ** 2, ph.wt, nt_T)
    den = window_sums(n[:, None] * n[None, :], ph.wt, nt_T)
    return [(0.5 * (1 + a_ / c_), 0.5 * (1 + b_ / e_)) for (a_, b_), (c_, e_) in zip(num, den)]


def closed_V(d, T):
    """Vbar of the objective's closed-form photons alone (no finite-pulse table) at the delay window T"""
    k = o.prepare(torch.as_tensor(d['C']).double(), d['coords'], d['beta'], d['kappa'], d['pos'], d['w'])[3]
    T = torch.tensor(float(T), dtype=torch.float64)
    E = em1(k['al'] * T)
    Ipp = T * (torch.einsum('ijm,im->ij', k['Kpp_m'], E) + torch.einsum('ijn,jn->ij', k['Kpp_n'], E.conj())).real
    Eh = em1(k['hr'] * T)
    Ihh = T * (torch.einsum('ijm,ijm->ij', k['Khh_m'], Eh) + torch.einsum('ijn,ijn->ij', k['Khh_n'], Eh.conj())).real
    return float((k['Wl'] * Ihh).sum() / (k['W'] * Ipp).sum())


def device(name):
    torch.set_num_threads(int(os.environ.get('BKM_THREADS', '4')))
    d, chk = load(name)
    bkc = json.loads((HERE.parent / 'bk_check.json').read_text())[name]
    # the target of the design, or of every design whose hand-tuned baseline this cut is (Table S2 rows)
    tgts = [f'{k}{x:g}' for k, x in (registry.target(n) for n in registry.DES if n == name or registry.partner(n) == name)]
    wins = {g: (bkc['targets'][g]['T_star_ns'] * 1e-9, bkc['targets'][g]['T_bk_kept_ns'] * 1e-9) for g in tgts}
    wins['30ns'] = (30e-9, 30e-9)
    nt_T = [x / DT_GRID_S for T in wins.values() for x in T]
    ph = Photons(d['beta'], d['kappa'])
    coords = [torch.as_tensor(c).double() for c in d['coords']]
    Cbox = torch.as_tensor(d['C']).double()
    gfun = coupling(d)
    C_of = lambda p: tricubic_even_y(Cbox, coords, p)

    def phases(p, drive):
        return DRIVE[drive] * K_L * p[:, 2] - torch.angle(gfun(p))

    def evaluate(traj, w, configs):
        res = {}
        p0 = traj[0]
        C0 = C_of(p0)
        for tag, drive, use_phase in configs:
            th0 = phases(p0, drive) if use_phase else torch.zeros_like(C0)
            rows = {}
            for dt, p in traj.items():
                C2 = C_of(p)
                th2 = phases(p, drive) if use_phase else torch.zeros_like(C2)
                rows[str(dt)] = pack(fidelity(ph, C0, C2, th0, th2, w, nt_T))
            rows['inf'] = pack(fidelity_inf(ph, C0, th0, w, nt_T))
            res[tag] = rows
        return res

    def pack(f):
        # f: (delay, fixed) per window of nt_T; the delay rule at T*, the fixed rule at T_bk
        return {g: dict(delay=f[2 * i][0], fixed=f[2 * i + 1][1]) for i, g in enumerate(wins)}

    pos, w = torch.as_tensor(d['pos']).double(), torch.as_tensor(d['w']).double()
    r = dict(check=chk, windows_ns={k: [x * 1e9 for x in v] for k, v in wins.items()},
             table_S2={g: dict(half_1pV=bkc['targets'][g]['half_1pV'], F_bk=bkc['targets'][g]['F_at_kept'],
                               V=bkc['targets'][g]['V']) for g in tgts})
    # the static grid model against the objective's closed form and the full objective at T*
    r['check'].update(V_closed_Tstar={g: closed_V(d, wins[g][0]) for g in tgts},
                      V_full_Tstar={g: bkc['targets'][g]['V'] for g in tgts})
    traj, de = trajectories(d['tweezer'], pos, 100.0, DELAYS_NS)
    r['check']['verlet_rms_dE_kT'] = de
    full = [('trap_above', 'above', True), ('trap_below', 'below', True), ('trap_mode_only', 'none', True),
            ('trap_no_phase', 'none', False)]
    r['T100'] = evaluate(traj, w, full)
    traj_s1, _ = trajectories(d['tweezer'], pos, 100.0, DELAYS_NS, seed=1)
    r['T100'].update({'trap_above_seed1': evaluate(traj_s1, w, [('x', 'above', True)])['x']})
    traj_f, _ = trajectories(d['tweezer'], pos, 100.0, DELAYS_NS, free=True)
    r['T100'].update({'free_above': evaluate(traj_f, w, [('x', 'above', True)])['x']})
    p15, w15 = boltzmann(d, 15.0)
    traj15, _ = trajectories(d['tweezer'], p15, 15.0, DELAYS_NS)
    r['T15'] = evaluate(traj15, w15, [('trap_above', 'above', True), ('trap_mode_only', 'none', True)])
    a, g = r['T100']['trap_above'], tgts[0]
    print(name, json.dumps(r['check']), '| %s F(0) delay %.5f fixed %.5f | dF 100 ns %.5f %.5f | 300 ns %.5f %.5f' % (
        g, a['0'][g]['delay'], a['0'][g]['fixed'],
        a['100'][g]['delay'] - a['0'][g]['delay'], a['100'][g]['fixed'] - a['0'][g]['fixed'],
        a['300'][g]['delay'] - a['0'][g]['delay'], a['300'][g]['fixed'] - a['0'][g]['fixed']), flush=True)
    return name, r


def table():
    """rows of Table S3 in Table S2's order: F at the target at zero delay (Table S2) and with delays of 100 and 300 ns
    between the excitation pulses (fixed windows at T_bk, trap on, pulse along z, mean of the two velocity draws,
    100 uK), then the ranges quoted in the text"""
    res = json.loads((HERE / 'bk_motion.json').read_text())
    dF = lambda rows, g, t: rows[t][g]['fixed'] - rows['0'][g]['fixed']
    out = {}
    for n in registry.DES:
        g = '{}{:g}'.format(*registry.target(n))
        for dev, lab in ((registry.partner(n), f'$n={registry.n_of(registry.partner(n))}$'), (n, n)):
            r = res[dev]['T100']
            F0 = res[dev]['table_S2'][g]['F_bk']
            F = [F0] + [F0 + 0.5 * (dF(r['trap_above'], g, t) + dF(r['trap_above_seed1'], g, t)) for t in ('100', '300')]
            out[(n, dev)] = dict(F=F, cold=[dF(res[dev]['T15']['trap_above'], g, t) for t in ('100', '300')],
                                 free=dF(r['free_above'], g, '300') / dF(r['trap_above'], g, '300'))
            print(f"{lab} & {F[0]:.3f} & {F[1]:.3f} & {F[2]:.3f} \\\\")
    for t, k in (('100 ns', 1), ('300 ns', 2)):
        for kind, keep in (('designs', lambda n, d: d == n), ('baselines', lambda n, d: d != n)):
            v = [o['F'][0] - o['F'][k] for (n, d), o in out.items() if keep(n, d)]
            c = [-o['cold'][k - 1] for (n, d), o in out.items() if keep(n, d)]
            print(f'{t} {kind}: -dF {min(v):.4f}-{max(v):.4f} (100 uK), {min(c):.5f}-{max(c):.5f} (15 uK)')
    ratio = [(o['F'][0] - o['F'][k]) / -o['cold'][k - 1] for o in out.values() for k in (1, 2)]
    print(f"100 uK / 15 uK loss ratio {min(ratio):.1f}-{max(ratio):.1f}; trap off / on at 300 ns "
          f"{min(o['free'] for o in out.values()):.3f}-{max(o['free'] for o in out.values()):.3f}")
    D, B = out[('D', 'D')]['F'], out[('D', registry.partner('D'))]['F']
    print('D - baseline:', ' '.join(f'{D[k] - B[k]:.5f} ({(D[k] - B[k]) / (1 - B[k]):.3f} of 1-F)' for k in range(3)))


def main():
    if sys.argv[1:] == ['--table']:
        return table()
    from multiprocessing import Pool
    names = sys.argv[1:] or [n for n in DEVICES if (registry.RUNS / f'v7_phase_{n}' / 'v5_it000.pt').exists()]
    out = HERE / 'bk_motion.json'
    res = json.loads(out.read_text()) if out.exists() else {}
    with Pool(min(len(names), int(os.environ.get('BKM_PROCS', '6')))) as p:
        for n, r in p.imap_unordered(device, names):
            res[n] = r
            out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
