"""The paper's objective re-scores the saved objective inputs of designs A and D and of the hand-tuned cavity they
start from to the values of their runs (CPU). Needs the coincidence table and the dumps of the release
(scripts/fetch_data.py); skipped without them."""
import re
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'data' / 'runs'
TABLE = ROOT / 'src' / 'atomcavity' / 'data' / 'coinc_pairs_tp120_gate3sigma_field_cav.npz'
# the objective as the paper's runs evaluate it (--objective v6 --rule pairs --gate 3sigma_field --cavity_table explicit
# --t_p_ps 120 --hidden_doubles --dark_nojump)
PARAMS = dict(V_target=0.99, T_att_us=5.0, t_p_ps=120.0, T_w_max_ns=30.0, eta_fib=0.99, K_C=75, R_floor=None,
              rule='pairs', gate='3sigma_field', leak=False, cavity='explicit', hidden_doubles=True, dark_nojump=True)
# (run, dump, R_floor, the value re-scored on a CPU); the GPU runs logged the same to the printed digits
CASES = [('v7_handstart99_k12', 'v5_it172.pt', None, 20918.407491960696),          # design A: R (1/s) at V >= 0.99
         ('v7_handstart_r10k_k12', 'v5_it201.pt', 1e4, 0.9936903301194965),     # design D: V at 1e4 pairs/s
         ('v7_hand_k12', 'v5_it000.pt', None, 15595.116071136088)]               # the cut both start from


@pytest.fixture(scope='module')
def objective():
    if not TABLE.exists():
        pytest.skip('the coincidence table is not here (python scripts/fetch_data.py --only table)')
    from atomcavity.objective_v6 import ObjectiveV6
    return ObjectiveV6(dict(PARAMS))


def _logged(run, it, R_floor):
    """The value the run logged for iteration it (R in 1/s, or V)."""
    row = re.search(rf'^\[ *{it}\|lbfgs \] (?:V=([0-9.]+) +)?R= *([0-9.]+)k/s', (RUNS / run / 'campaign.log').read_text(),
                    re.M)
    return float(row.group(1)) if R_floor else float(row.group(2)) * 1e3


@pytest.mark.parametrize('run, dump, R_floor, value', CASES)
def test_rescore(objective, run, dump, R_floor, value):
    path = RUNS / run / dump
    if not path.exists():
        pytest.skip(f'{path.relative_to(ROOT)} is not here (python scripts/fetch_data.py --only dumps)')
    d = torch.load(path, map_location='cpu', weights_only=False)
    objective.P['R_floor'] = R_floor
    try:
        with torch.no_grad():
            _, R, a = objective(torch.as_tensor(d['C']), d['coords'], d['beta'], d['kappa'], d['pos'], d['w'])
    finally:
        objective.P['R_floor'] = None
    got = a['V_at_Tw'] if R_floor else float(R)
    assert a['feasible'] and got == pytest.approx(value, rel=1e-7)
    it = int(dump[5:8])
    assert got == pytest.approx(_logged(run, it, R_floor), abs=5.01e-9 if R_floor else 5.01)


def test_eta_fib_scaling(objective):
    """Another waveguide-to-fiber efficiency (the paper's 0.97) keeps the window at the threshold and scales the pair
    rate by its square (design A)."""
    path = RUNS / 'v7_handstart99_k12' / 'v5_it172.pt'
    if not path.exists():
        pytest.skip(f'{path.relative_to(ROOT)} is not here (python scripts/fetch_data.py --only dumps)')
    from atomcavity.objective_v6 import ObjectiveV6
    d = torch.load(path, map_location='cpu', weights_only=False)
    args = (torch.as_tensor(d['C']), d['coords'], d['beta'], d['kappa'], d['pos'], d['w'])
    with torch.no_grad():
        _, R, a = objective(*args)
        _, R97, a97 = ObjectiveV6(dict(PARAMS, eta_fib=0.97))(*args)
    assert a97['T_w_ns'] == pytest.approx(a['T_w_ns'], rel=1e-9)
    assert float(R97) == pytest.approx(float(R) * (0.97 / 0.99) ** 2, rel=1e-9)
