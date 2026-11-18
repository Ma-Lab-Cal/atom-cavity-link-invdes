"""The hidden-double table of the paper's objective, src/atomcavity/data/q_tp120_gate3sigma_field.npz.

q(C, kappa) = 1 - (clean detected photons after the gate) / (all detected photons after the gate), for the resonant
Gaussian pi pulse (intensity FWHM 120 ps) with the detectors open 216.2 ps after its peak; a clean photon is the only
quantum jump of the round in any channel (cavity or free space). Both come from the Barrett-Kok bright node
(atomcavity.barrett_kok.BrightNode: chi the clean amplitude, p the unconditioned detected count); beta and eta_fib
cancel in the ratio. Stored at the detection windows TW; the objective uses the last (1 us: the whole photon).

Grids: those of the coincidence table (coinc_table.py): ln C = -6 .. 5 (step 0.125), kappa/2pi = 1.5 GHz x
(400 / 1.5)^(k / 25), k = 0..33.

    python scripts/tables/q_table.py --nproc 16
    python scripts/tables/q_table.py --check 0 20 33          # three kappa rows against the table in src/atomcavity/data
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
from atomcavity import barrett_kok as bk  # noqa: E402
from atomcavity.master_equation import gate_time  # noqa: E402

TP, GATE = 120e-12, '3sigma_field'
TG = gate_time(GATE, TP)
LNC = np.arange(-6.0, 5.0 + 1e-9, 0.125)
KAP = 2 * np.pi * 1.5e9 * (400.0 / 1.5) ** (np.arange(34) / 25)
TW = np.array([0.03e-9, 0.1e-9, 0.3e-9, 1e-9, 3e-9, 10e-9, 30e-9, 1e-6])     # the last: the whole photon
NSTEP, NF = 1280, 4
TABLE = ROOT / 'src' / 'atomcavity' / 'data' / f'q_tp{TP * 1e12:.0f}_gate{GATE}.npz'


def q_point(C, kap):
    """(q, all detected photons) at the windows TW."""
    b = bk.BrightNode(C, kap, 1.0, tp=TP, t_gate=TG, nstep=NSTEP, nf=NF)
    m = bk.BarrettKok.__new__(bk.BarrettKok)
    m.bright, m.t_gate = [b], TG
    m.t, m.h, m.ig, m.te = b.t, b.h, b.ig, b.te
    m._Xp = b.chi_pulse[b.ig:][None, :]; m.lam = b.lam[None, :]; m.c = b.c[None, :]
    clean = np.array([float(np.real(m.overlaps(T)[0, 0])) for T in TW])
    allp = np.array([b.p(T) for T in TW])
    return 1.0 - clean / allp, allp


def work(ik):
    t = time.time()
    r = [q_point(math.exp(c), float(KAP[ik])) for c in LNC]
    return ik, np.array([x[0] for x in r]), np.array([x[1] for x in r]), time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nproc', type=int, default=os.cpu_count())
    ap.add_argument('--out', default=str(TABLE))
    ap.add_argument('--check', type=int, nargs='+', default=None, metavar='K', help='recompute kappa rows K and compare')
    a = ap.parse_args()
    rows = a.check if a.check is not None else range(len(KAP))
    Q = np.zeros((len(KAP), len(LNC), len(TW))); Pd = np.zeros_like(Q)
    t = time.time()
    with Pool(min(a.nproc, len(rows))) as p:
        for ik, q, pd, dt in p.imap_unordered(work, rows):
            Q[ik], Pd[ik] = q, pd
            print(f'kappa {ik} ({KAP[ik] / 2 / math.pi / 1e9:.2f} GHz) {dt:.0f}s wall {time.time() - t:.0f}s | q(1 us) '
                  f'min {q[:, -1].min():.2e} max {q[:, -1].max():.2e}', flush=True)
    if a.check is not None:
        z = np.load(TABLE)
        for ik in rows:
            err = np.abs(Q[ik] - z['q_TW'][ik]).max()
            print(f'kappa row {ik}: max |q_new - q_table| = {err:.2e} (q up to {z["q_TW"][ik].max():.3f})')
        return
    np.savez(a.out, lnC=LNC, lnkappa=np.log(KAP), TW=TW, q=Q[:, :, -1], q_TW=Q, p_TW=Pd, tp=np.array(TP),
             gate=np.array(GATE), t_gate=np.array(TG), nstep=NSTEP, nf=NF,
             model='hidden-double fraction 1 - clean/all detected photons after the gate (barrett_kok.BrightNode)')
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
