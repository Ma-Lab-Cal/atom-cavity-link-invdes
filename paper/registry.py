"""The paper's devices: designs A-F, each the best iterate of an L-BFGS run started from a hand-tuned cavity (the uncut
cavity with its first n periods removed); the hand-tuned baselines they are compared with; and the six designs
of Supplement 1, Section S8 (A'-F', the same optimizations started from the uncut cavity). Every run's outputs are in
data/runs/<run>/ (the objective-input dumps v5_it*.pt come from the release asset, scripts/fetch_data.py) and every
device's checkpoint in designs/checkpoints/."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / 'data' / 'runs'
CKPT = ROOT / 'designs' / 'checkpoints'
sys.path.insert(0, str(ROOT / 'src'))
# name: run, first kept cell k (the hand-tuned start removes front cells 4..k-1: n = k - 4 periods), target ('V':
# threshold, 'R': pair rate in s^-1), colour, marker (colour-blind checked within each group, all pairs; across groups
# the worst pair, A/D protan, is separated by the markers)
DES = {'A': ('v7_handstart99_k12', 12, ('V', 0.99), '#bd8c0f', 'o'),
       'B': ('v7_handstart97_k9', 9, ('V', 0.97), '#d14205', 's'),
       'C': ('v7_handstart95_k8', 8, ('V', 0.95), '#932533', 'D'),
       'D': ('v7_handstart_r10k_k12', 12, ('R', 1e4), '#2a7d34', 'v'),
       'E': ('v7_handstart_r50k_k9', 9, ('R', 5e4), '#1a56b0', '^'),
       'F': ('v7_handstart_r100k_k7', 7, ('R', 1e5), '#a560d0', 'P')}
X_SHIFT = {13: -4.7040, 12: -4.5440, 9: -4.0640, 8: -3.9040, 7: -3.7440, 6: -3.5520, 4: -3.2320}   # domain shift (logs)
# the hand-tuned baseline of each design: the cut best at its target at the paper's eta_fib among n = 1..11
# (hand/pairs.json). The two differ from the runs' starts for D, whose start n = 8 is best at A's target while n = 9 is
# best at 1e4 /s, and for F, whose start n = 3 has the cooperativity closest to F's but does not reach 1e5 /s at ETA_FIB,
# while n = 2 does
BASELINE = {'D': 13, 'F': 6}
HANDS = tuple(f'k{k}' for k in sorted({v[1] for v in DES.values()} | set(BASELINE.values()), reverse=True))  # k13..k6
# the same targets started from the uncut cavity (Supplement S8): name: run (all cells 4-69 kept)
UNCUT = {'A': 'v7_gds120_v99_mfs80_dftwq_32_15', 'B': 'v7_gds120_v97_mfs80_dftwq_32_15',
         'C': 'v7_gds120_v95_mfs80_dftwq_32_15', 'D': 'v7_gds120_r10k_mfs80_dftwq_32_15',
         'E': 'v7_gds120_r50k_mfs80_dftwq_32_15', 'F': 'v7_gds120_r100k_mfs80_dftwq_32_15'}
UNCUT_SEED = 'v7_gds120_v95_mfs80_dftwq_32_15'          # its it0: the uncut cavity, re-pinned onto D2
# the waveguide-to-fiber efficiency of the paper's figures of merit, and the one the runs used (their campaign logs and
# the dumps' aux). At a fixed window every pair rate scales as eta_fib^2 and the visibility does not depend on it.
ETA_FIB, RUN_ETA_FIB = 0.97, 0.99


def tload(p):
    p = Path(p)
    if not p.exists():
        raise SystemExit(f'{p} is missing: the objective-input dumps come from the release asset '
                         f'(python scripts/fetch_data.py)')
    return torch.load(p, map_location='cpu', weights_only=False)


def partner(name):
    """The hand-tuned baseline of design name ('k12', ...)."""
    return f'k{BASELINE.get(name, DES[name][1])}'


def start(name):
    """The hand-tuned cut that the run of design name started from."""
    return f'k{DES[name][1]}'


def n_of(hand):
    """Periods removed by the cut 'k<k>'."""
    return int(hand[1:]) - 4


def target(name):
    return DES[name][2]


def checkpoint(name):
    """The checkpoint of a design ('A'..'F', 'A_from_uncut'.., 'uncut') or of a hand-tuned cut ('k12', ...)."""
    return CKPT / (f'hand_n{n_of(name)}.pt' if name.startswith('k') else f'{name}.pt')


def dump_path(name):
    """The v5 dump (objective inputs) of a design ('A'..'F': its best iterate; 'A_from_uncut'..: the S8 designs;
    'uncut': the uncut cavity) or of a hand-tuned cut ('k12', ...)."""
    if name.startswith('k'):
        return RUNS / f'v7_hand_{name}' / 'v5_it000.pt'
    run = UNCUT_SEED if name == 'uncut' else UNCUT[name[0]] if name.endswith('_from_uncut') else DES[name][0]
    it = int(torch.load(checkpoint(name), map_location='cpu', weights_only=False)['iter'])
    return RUNS / run / f'v5_it{it:03d}.pt'


def dump(name):
    return tload(dump_path(name))
