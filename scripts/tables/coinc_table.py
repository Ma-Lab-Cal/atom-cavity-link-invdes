"""The explicit-cavity coincidence table of the paper's objective,
src/atomcavity/data/coinc_pairs_tp120_gate3sigma_field_cav.npz (release asset; scripts/fetch_data.py).

Two independent nodes, each an explicit atom + cavity (Fock 0..3) driven by a resonant Gaussian pi pulse (intensity
FWHM 120 ps), detectors open 3 standard deviations of the field envelope after the pulse peak (3 t_p / (2 sqrt ln 2) =
216.2 ps), detection rule 'pairs' (every c-d pair within the window), beta 1, eta_fib 0.99, the relative drive phase
averaged over four phases (nodes/twonode_exact.py). For each (C_A, C_B, kappa, T) the table holds D = P - S: the exact
coincidences minus the objective's own two-pole closed form after the gate (ObjectiveV6._kernels), for the reference
(distinguishable) and the interfering pairs, and the single-node counts N1, N2. The pulse is integrated on 2000 steps
over [-4 t_p, 4 t_p]; after it every integral is done in the eigenbasis of the Liouvillian.

Grids: ln C = -6 .. 5 (step 0.125, 89 values), T = 10 ps .. 30 ns (96 values, geometric), kappa/2pi = 1.5 GHz x
(400 / 1.5)^(k / 25), k = 0..33 (1.5 GHz .. 2.39 THz). One process per kappa row (~10-45 min each on one core);
per-row results in --work, so an interrupted run resumes.

    python scripts/tables/coinc_table.py --nproc 26             # the whole table (~3 h on 26 cores)
    python scripts/tables/coinc_table.py --check 33 --lnC 0 48 88
        # the pairs of three ln C values in kappa row 33, against the table in src/atomcavity/data
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'
import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(HERE / 'nodes'))
from atomcavity.master_equation import gate_time  # noqa: E402

TP, GATE = 120e-12, '3sigma_field'
TG = gate_time(GATE, TP)
LNC = np.arange(-6.0, 5.0 + 1e-9, 0.125)
TS = np.geomspace(1e-11, 3e-8, 96)
KAP = 2 * np.pi * 1.5e9 * (400.0 / 1.5) ** (np.arange(34) / 25)
NSTEP, NFOCK = 2000, 4
TABLE = ROOT / 'src' / 'atomcavity' / 'data' / f'coinc_pairs_tp{TP * 1e12:.0f}_gate{GATE}_cav.npz'


def set_gate():
    """Every gate lookup of the node code returns this gate."""
    import cav_node as cn
    import twonode_exact as te
    f = lambda tp, n_sigma=3.0: TG
    te.gate_sigma = f; cn.gate_sigma = f


def closed_form(kappa, lnc):
    """The objective's two-pole closed form after this gate: (S_ref, S_int)[i, j, T] at beta 1."""
    import torch
    from atomcavity.objective import em1
    from atomcavity.objective_v6 import ObjectiveV6
    obj = ObjectiveV6({})
    obj.t_gate = TG
    Cb = torch.tensor(np.exp(lnc), dtype=torch.float64); wb = torch.ones(len(lnc), dtype=torch.float64)
    k = obj._kernels(Cb, wb, torch.tensor(1.0, dtype=torch.float64), torch.tensor(kappa, dtype=torch.float64))
    Sr, Si = [], []
    for T in TS:
        T = torch.tensor(float(T), dtype=torch.float64)
        E = em1(k['al'] * T)
        Ipp = T * (torch.einsum('ijm,im->ij', k['Kpp_m'], E) + torch.einsum('ijn,jn->ij', k['Kpp_n'], E.conj())).real
        Eh = em1(k['hr'] * T)
        Ihh = T * (torch.einsum('ijm,ijm->ij', k['Khh_m'], Eh) + torch.einsum('ijn,ijn->ij', k['Khh_n'], Eh.conj())).real
        Sr.append((0.5 * k['W'] * Ipp).numpy()); Si.append((0.5 * k['W'] * Ihh).numpy())
    return np.stack(Sr, -1), np.stack(Si, -1)


def row(ik, idx=None):
    """D_ref, D_hom (i, j, T), N1 (i), N2 (i, T) of kappa row ik, for the ln C indices idx (default: all)."""
    set_gate()
    from twonode_fast import FastNode, pair_v
    lnc = LNC if idx is None else LNC[list(idx)]
    kap = float(KAP[ik])
    nodes = [FastNode(math.exp(c), kap, True, tp=TP, Ts=TS, nstep=NSTEP, nfock=NFOCK) for c in lnc]
    assert all(abs(x.tg - TG) < 1e-18 for x in nodes)
    n = len(lnc); Pr = np.zeros((n, n, len(TS))); Ph = np.zeros_like(Pr)
    for i in range(n):
        for j in range(i, n):
            a, b = pair_v(nodes[i], nodes[j], TS)
            Pr[i, j] = Pr[j, i] = a; Ph[i, j] = Ph[j, i] = b
    Sr, Si = closed_form(kap, lnc)
    return dict(kappa=kap, D_ref=Pr - Sr, D_hom=Ph - (Sr - Si), N1=np.array([x.N1 for x in nodes]),
                N2=np.array([x.N2 for x in nodes]))


def work(args):
    ik, out = args
    t = time.time()
    np.savez(out / f'k{ik:02d}.npz', **row(ik))
    return ik, time.time() - t


def check(ik, idx):
    z, r = np.load(TABLE), row(ik, idx)
    assert np.allclose(z['lnkappa'][ik], math.log(KAP[ik]), rtol=0, atol=1e-12)
    sel = np.ix_(idx, idx)
    for key in ('D_ref', 'D_hom'):
        ref = z[key][ik][sel]
        err = np.abs(r[key] - ref).max() / np.abs(ref).max()
        print(f'kappa row {ik} ({KAP[ik] / 2 / math.pi / 1e9:.1f} GHz), ln C {", ".join(f"{LNC[i]:g}" for i in idx)}: '
              f'{key} max |new - table| / max |table| = {err:.2e}')
    err = np.abs(r['N1'] - z['N1'][ik][idx]).max() / np.abs(z['N1'][ik][idx]).max()
    print(f'  N1 max relative difference {err:.2e}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nproc', type=int, default=os.cpu_count())
    ap.add_argument('--work', default=str(HERE / 'work_coinc'), help='per-kappa results (restartable)')
    ap.add_argument('--out', default=str(TABLE))
    ap.add_argument('--check', type=int, default=None, metavar='K', help='recompute part of kappa row K and compare')
    ap.add_argument('--lnC', type=int, nargs='+', default=[0, 48, 88], help='--check: ln C indices')
    a = ap.parse_args()
    if a.check is not None:
        check(a.check, a.lnC)
        return
    work_dir = Path(a.work); work_dir.mkdir(parents=True, exist_ok=True)
    print(f't_p {TP * 1e12:.0f} ps, gate {GATE} = {TG * 1e12:.2f} ps after the peak, nstep {NSTEP}, Fock 0..{NFOCK - 1}, '
          f'{len(KAP)} kappa x {len(LNC)} ln C x {len(TS)} T', flush=True)
    todo = [ik for ik in range(len(KAP)) if not (work_dir / f'k{ik:02d}.npz').exists()]
    t = time.time()
    with Pool(a.nproc) as p:
        for ik, dt in p.imap_unordered(work, [(ik, work_dir) for ik in todo]):
            print(f'kappa {ik} ({KAP[ik] / 2 / math.pi / 1e9:.2f} GHz) done in {dt:.0f}s; wall {time.time() - t:.0f}s',
                  flush=True)
    D_ref = np.zeros((len(KAP), len(LNC), len(LNC), len(TS))); D_hom = np.zeros_like(D_ref)
    N1 = np.zeros((len(KAP), len(LNC))); N2 = np.zeros((len(KAP), len(LNC), len(TS)))
    for ik in range(len(KAP)):
        z = np.load(work_dir / f'k{ik:02d}.npz')
        D_ref[ik], D_hom[ik], N1[ik], N2[ik] = z['D_ref'], z['D_hom'], z['N1'], z['N2']
    np.savez(a.out, lnC=LNC, T=TS, lnkappa=np.log(KAP), beta=np.array([1.0]), D_ref=D_ref, D_hom=D_hom, N1=N1, N2=N2,
             tp=np.array(TP), rule=np.array('pairs'), gate=np.array(GATE), t_gate=np.array(TG), S_gated=np.array(True),
             eta_fib=np.array(0.99), phases=np.arange(4) * np.pi / 2, nstep=NSTEP, nfock=NFOCK,
             model='explicit atom + cavity (Fock 0..3), exact single-node decomposition, 120-ps resonant pi pulse')
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
