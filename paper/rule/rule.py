"""The analytic design rule against the exact objective (CPU).

Reduced model. Each atom of the cloud (cooperativity C_i, weight w_i) emits an exponential photon at the Purcell rate
Gamma_i = gamma (1 + C_i) into the waveguide with efficiency eta_i = beta eta_fib C_i / (1 + C_i) (bad-cavity limit);
both detectors open t_g after the pulse peak. Two photons i, j meet on the coupler; with a coincidence window T,
    P_ij(T) = e^{-(G_i + G_j) t_g} [1 - (G_i e^{-G_j T} + G_j e^{-G_i T}) / (G_i + G_j)]      distinguishable photons
    I_ij(T) = e^{-(G_i + G_j) t_g} 4 G_i G_j / (G_i + G_j)^2 [1 - e^{-(G_i + G_j) T / 2}]      the interfering part
    N_ref = (1/2) sum w_i w_j eta_i eta_j P_ij,   N_int = (1/2) sum w_i w_j eta_i eta_j c_i c_j I_ij,   c = (1 - q) s
    Vbar = N_int / N_ref,   R = 2 N_ref / T_att
with the two per-atom errors at leading order (tables_check.py, dark_pt.py):
    q = j_q gamma tau_p (1 + C)                          re-excitation by the rest of the pulse, j_q = 0.2188
    1 - s = s_0 + s_1 C                                   dark atom: off-resonant excitation, its scattering, Raman
Moment form (small window, x = Gamma T): 1 - Vbar = e_0 + e_1 C + (sigma_r^2 / 2) u^2 phi(x), u = C / (1 + C),
phi(x) = x^2 / 6 + ..., e_0 = 2 (j_q gamma tau_p + s_0), e_1 = 2 (j_q gamma tau_p + s_1), and R ~ u^2 (1 - e^{-x}).
At fixed Vbar the rate u sqrt(B), B = 1 - V_th - e_0 - e_1 C, is largest at
    C* = [-3 + sqrt(9 + 8 (1 - V_th - e_0) / e_1)] / 2,
independent of the spread sigma_r and of beta.

Tests (no fitted constant):
  1. the reduced model against the exact objective on each design's own cloud: V_max, T_w and R at the threshold;
  2. the optimum along the cooperativity scale C -> lambda C (the design's C shape, beta, kappa fixed), exact and
     reduced, against the design's own <C> and against C*.

    python rule.py      # -> rule.json, printed table
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid, quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from atomcavity.objective_v6 import ObjectiveV6, tricubic_even_y  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import registry  # noqa: E402

# the designs for a visibility threshold and their thresholds (registry.py)
DUMPS = {n: (None, t) for n, (_, _, (kind, t), _, _) in registry.DES.items() if kind == 'V'}
DUMPS.update([(registry.partner(n), v) for n, v in list(DUMPS.items())])     # and their hand-tuned baselines
GAM = 2 * math.pi * 6.0666e6
TP = 120e-12
SIG = TP / (2 * math.sqrt(math.log(2)))
T_ATT, ETA_FIB, T_MAX = 5e-6, registry.ETA_FIB, 30e-9
o = ObjectiveV6(dict(V_target=0.95, T_att_us=5.0, t_p_ps=120.0, T_w_max_ns=30.0, eta_fib=ETA_FIB, K_C=75, R_floor=None,
                     rule='pairs', gate='3sigma_field', leak=False, cavity='explicit', hidden_doubles=True,
                     dark_nojump=True))
T_G = o.t_gate


# ── the per-atom constants (no fit) ─────────────────────────────────────────────────────────────────────────────
def constants():
    J = quad(lambda x: math.sin(math.pi * ndtr(x)) ** 2, -12, 12, limit=400)[0]
    j_q = J * SIG / (4 * TP)
    d1 = 2 * math.pi * (6.834682611e9 - 266.650e6); d2 = -2 * math.pi * 266.650e6
    t = np.linspace(-12 * SIG, 12 * SIG, 400001)
    Om = math.pi / (math.sqrt(2 * math.pi) * SIG) * np.exp(-t ** 2 / (2 * SIG ** 2))
    ce = -0.5j * math.sqrt(0.5) * cumulative_trapezoid(Om * np.exp(1j * d1 * t), t, initial=0)
    cM = -0.5j * math.sqrt(1 / 6) * np.trapz(Om * np.exp(-1j * d2 * t) * ce, t)
    s_end = abs(ce[-1]) ** 2
    I_sc = np.trapz(abs(ce) ** 2 - s_end * (t > 0), t)
    s0 = s_end + GAM * I_sc + abs(cM) ** 2
    s1 = GAM * I_sc * 2 / 3
    a = j_q * GAM * TP
    return dict(J=J, j_q=j_q, a=a, s0=s0, s1=s1, e0=2 * (a + s0), e1=2 * (a + s1), s_end=s_end, s_sc=GAM * I_sc,
                s_raman=abs(cM) ** 2)


K = constants()


def C_star(V_th, e0=K['e0'], e1=K['e1']):
    return 0.5 * (-3 + math.sqrt(9 + 8 * (1 - V_th - e0) / e1))


def C_star_gate(V_th, tg=T_G, e0=K['e0'], e1=K['e1'], k=1.0):
    """Optimum of u sqrt(B) e^{-2 gamma (1 + C) t_g}: 1 / [C (1 + C)] = k e1 / (2 B) + 2 gamma t_g, B = 1 - V_th - e0 - k e1 C
    (k = C~ / <C>, the coincidence weighting of the per-atom errors; k = 1 for a uniform cloud). t_g = 0: C_star."""
    B0 = 1 - V_th - e0
    f = lambda C: 1 / (C * (1 + C)) - k * e1 / (2 * (B0 - k * e1 * C)) - 2 * GAM * tg
    return brentq(f, 1e-9, B0 / (k * e1) * (1 - 1e-12))


def window_rho(x):
    """rho = eps / nu at x = Gamma T_w: eps = d ln(1 - e^-x) / d ln x (the window gain), nu = d ln phi / d ln x (the
    spread term); 1/2 for x -> 0, falling as the gain saturates."""
    phi = lambda y: 1 - y * math.exp(-y) * (1 + y / 2) / (1 - math.exp(-y))
    h = 1e-6 * x
    nu = (math.log(phi(x + h)) - math.log(phi(x - h))) / (math.log(x + h) - math.log(x - h))
    return x * math.exp(-x) / (1 - math.exp(-x)) / nu


def C_star_window(V_th, x, k=1.0, tg=T_G, e0=K['e0'], e1=K['e1']):
    """Optimum at a finite window x = Gamma T_w (rho = window_rho(x)):
    2 (1 - rho) / [C (1 + C)] = rho k e1 / B + 2 gamma t_g, B = 1 - V_th - e0 - k e1 C; rho = 1/2 gives C_star_gate."""
    B0, rho = 1 - V_th - e0, window_rho(x)
    f = lambda C: 2 * (1 - rho) / (C * (1 + C)) - rho * k * e1 / (B0 - k * e1 * C) - 2 * GAM * tg
    return brentq(f, 1e-9, B0 / (k * e1) * (1 - 1e-12))


# ── the reduced model on a cloud ────────────────────────────────────────────────────────────────────────────────
class Reduced:
    def __init__(self, Cb, wb, beta, tg=None):
        tg = T_G if tg is None else tg
        self.C, self.w = np.asarray(Cb, float), np.asarray(wb, float)
        self.G = GAM * (1 + self.C)
        self.eta = beta * ETA_FIB * self.C / (1 + self.C)
        q = K['a'] * (1 + self.C)
        s = 1 - (K['s0'] + K['s1'] * self.C)
        self.c = (1 - q) * s
        Gi, Gj = self.G[:, None], self.G[None, :]
        self.Gi, self.Gj, self.Gs = Gi, Gj, Gi + Gj
        ww = (self.w * self.eta)[:, None] * (self.w * self.eta)[None, :] * np.exp(-self.Gs * tg)
        self.Wr, self.Wi = ww, ww * self.c[:, None] * self.c[None, :] * 4 * Gi * Gj / self.Gs ** 2

    def counts(self, T):
        P = 1 - (self.Gi * np.exp(-self.Gj * T) + self.Gj * np.exp(-self.Gi * T)) / self.Gs
        I = 1 - np.exp(-self.Gs * T / 2)
        return 0.5 * (self.Wr * P).sum(), 0.5 * (self.Wi * I).sum()

    def V(self, T):
        nr, ni = self.counts(T)
        return ni / nr

    def R(self, T):
        return 2 * self.counts(T)[0] / T_ATT


def exact_curves(prep):
    _, _, _, k, D = prep
    def f(T):
        with torch.no_grad():
            nr, ni = o._counts(k, D, torch.tensor(float(T), dtype=torch.float64))
        return float(nr), float(ni)
    return f


def at_threshold(counts, V_th, Tg=np.geomspace(1e-12, T_MAX, 400)):
    """(V_max, R at the widest window with Vbar >= V_th, that window) from counts(T) -> (N_ref, N_int)."""
    c = [counts(T) for T in Tg]
    V = np.array([ni / nr for nr, ni in c]); R = np.array([2 * nr / T_ATT for nr, _ in c])
    ok = np.nonzero(V >= V_th)[0] if V_th is not None else []
    if len(ok) == 0:
        return float(V.max()), 0.0, 0.0
    i = int(ok[-1])
    if i == len(Tg) - 1:
        return float(V.max()), float(R[-1]), T_MAX
    g = lambda lT: (lambda nr, ni: ni / nr)(*counts(math.exp(lT))) - V_th
    lT = brentq(g, math.log(Tg[i]), math.log(Tg[i + 1]), xtol=1e-12)
    return float(V.max()), 2 * counts(math.exp(lT))[0] / T_ATT, math.exp(lT)


def V_at_rate(counts, Rf, Tg=np.geomspace(1e-12, T_MAX, 300)):
    """Vbar of counts(T) -> (N_ref, N_int) at the narrowest window reaching the pair rate Rf (nan if none)."""
    R = np.array([2 * counts(T)[0] / T_ATT for T in Tg])
    if R[-1] < Rf:
        return float('nan')
    i = int(np.nonzero(R >= Rf)[0][0])
    lo = math.log(Tg[i - 1]) if i > 0 else math.log(1e-13)
    lT = brentq(lambda l: 2 * counts(math.exp(l))[0] / T_ATT - Rf, lo, math.log(Tg[i]), xtol=1e-12)
    nr, ni = counts(math.exp(lT))
    return ni / nr


def load(name):
    """The v5 dump of a design ('A'..'F') or of a hand-tuned cut ('k12', ...)."""
    return registry.dump(name)


def cloud(d, lam=1.0):
    """bins of the cloud for C -> lam C (the objective's own binning) and the exact-objective inputs"""
    Cbox = torch.as_tensor(d['C']).double() * lam
    prep = o.prepare(Cbox, d['coords'], d['beta'], d['kappa'], d['pos'], d['w'])
    return prep


def moments(prep):
    Cb, wb = prep[0].numpy(), prep[1].numpy()
    m = (wb * Cb).sum()
    sd = math.sqrt((wb * (Cb - m) ** 2).sum())
    eta = Cb / (1 + Cb)
    mp = (wb * eta * Cb).sum() / (wb * eta).sum()         # photon-weighted
    return dict(C_mean=m, C_photon=mp, sigma_r=sd / m)


def main():
    out = dict(constants=K, C_star={str(v): C_star(v) for v in (0.95, 0.97, 0.98, 0.99)}, designs={})
    print('constants: ' + ', '.join(f'{k} {v:.4g}' for k, v in K.items()))
    print('C* (closed form): ' + ', '.join(f'V {v}: {c:.3f}' for v, c in out['C_star'].items()))
    for name, (_, vt) in DUMPS.items():
        d = load(name)
        prep = cloud(d)
        mo = moments(prep)
        red = Reduced(prep[0].numpy(), prep[1].numpy(), d['beta'])
        ex = exact_curves(prep)
        rows = {}
        for V_th in ([vt] if vt else []) + [0.95, 0.97, 0.99]:
            if str(V_th) in rows:
                continue
            Vm_e, R_e, T_e = at_threshold(ex, V_th)
            Vm_r, R_r, T_r = at_threshold(red.counts, V_th)
            rows[str(V_th)] = dict(V_max_exact=Vm_e, V_max_rule=Vm_r, R_exact=R_e, R_rule=R_r, T_exact_ns=T_e * 1e9,
                                   T_rule_ns=T_r * 1e9)
        V0_e = (lambda nr, ni: ni / nr)(*ex(1e-12)); V0_r = red.V(1e-12)
        rec = dict(moments=mo, beta=d['beta'], kappa_2pi_GHz=d['kappa'] / 2 / math.pi / 1e9, V_th=vt, rows=rows,
                   V_small_exact=V0_e, V_small_rule=V0_r)
        print(f"\n{name}: <C> {mo['C_mean']:.3f} (photon-weighted {mo['C_photon']:.3f}), sigma_C/<C> {mo['sigma_r']:.3f}, "
              f"beta {d['beta']:.4f}, kappa/2pi {rec['kappa_2pi_GHz']:.1f} GHz; Vbar(T->0) exact {V0_e:.5f} rule {V0_r:.5f}")
        for k_, r in rows.items():
            print(f"  V_th {k_}: V_max exact {r['V_max_exact']:.5f} rule {r['V_max_rule']:.5f} | R exact "
                  f"{r['R_exact'] / 1e3:7.2f}k rule {r['R_rule'] / 1e3:7.2f}k | T_w exact {r['T_exact_ns']:6.2f} rule "
                  f"{r['T_rule_ns']:6.2f} ns")
        if vt:
            # optimum along the cooperativity scale (shape, beta, kappa fixed)
            def neg_R(llam, which):
                p = cloud(d, math.exp(llam))
                if which == 'exact':
                    return -at_threshold(exact_curves(p), vt)[1]
                return -at_threshold(Reduced(p[0].numpy(), p[1].numpy(), d['beta']).counts, vt)[1]
            scan = {}
            for which in ('exact', 'rule'):
                res = minimize_scalar(neg_R, bounds=(math.log(0.3), math.log(3.0)), args=(which,), method='bounded',
                                      options=dict(xatol=2e-3))
                lam = math.exp(res.x)
                scan[which] = dict(lam=lam, C_opt=lam * mo['C_mean'], R_opt=-res.fun, R_design=rows[str(vt)][
                    'R_exact' if which == 'exact' else 'R_rule'])
            rec['scale_opt'] = scan
            print(f"  optimum along C -> lambda C: exact lambda {scan['exact']['lam']:.3f} (<C>* {scan['exact']['C_opt']:.3f}, "
                  f"R {scan['exact']['R_opt'] / 1e3:.2f}k vs design {scan['exact']['R_design'] / 1e3:.2f}k); rule lambda "
                  f"{scan['rule']['lam']:.3f} (<C>* {scan['rule']['C_opt']:.3f}); closed-form C* {C_star(vt):.3f}")
        out['designs'][name] = rec
    (HERE / 'rule.json').write_text(json.dumps(out, indent=1))
    print('\nwrote', HERE / 'rule.json')


if __name__ == '__main__':
    main()
