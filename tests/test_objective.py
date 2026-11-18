"""The earlier v5 rate objective (objective.ObjectiveV5, whose loss conventions and window search the paper's
ObjectiveV6 reuses) against reference values of its original implementation.

tests/data/objective_ref.npz holds the objective's inputs (cooperativity on the atom box, waveguide fraction, linewidth,
tweezer cloud widths and trap-centre shift) for an earlier optimized design ('opt') and the uncut cavity ('seed'), and
the loss, rate, window, visibility ceiling and gradients the original implementation returned at V_target 0.99 and 0.98.
The paper's objective itself is tested on the paper's designs in test_paper_scores.py.
"""
import math
import os

import numpy as np
import pytest
import torch

from atomcavity.objective import ObjectiveV5, P2Table, sigma_nm

REF = np.load(os.path.join(os.path.dirname(__file__), 'data', 'objective_ref.npz'))
PARAMS = dict(T_uK=100.0, T_att_us=5.0, t_p_ps=80.0, T_w_max_ns=30.0, f_x_kHz=149.96, f_y_kHz=200.93,
              f_z_kHz=600.84, z0_nm=204.0, eta_fib=0.99, n_sobol_log2=15)
CASES = [(d, v) for d in ('opt', 'seed') for v in (99, 98)]


def _inputs(d):
    C = torch.tensor(REF[f'{d}_C'], requires_grad=True)
    coords = [torch.tensor(REF[f'{d}_coord{i}']) for i in range(3)]
    beta = torch.tensor(float(REF[f'{d}_beta']), dtype=torch.float64, requires_grad=True)
    kappa = torch.tensor(float(REF[f'{d}_kappa']), dtype=torch.float64, requires_grad=True)
    sig = torch.tensor(REF[f'{d}_sigma_um'], requires_grad=True)
    shift = torch.tensor(REF[f'{d}_center_shift_um'], requires_grad=True)
    return C, coords, beta, kappa, sig, shift


@pytest.mark.parametrize('d,v', CASES)
def test_matches_reference(d, v):
    C, coords, beta, kappa, sig, shift = _inputs(d)
    obj = ObjectiveV5(dict(PARAMS, V_target=v / 100), device='cpu')
    loss, R, aux = obj(C, coords, beta, kappa, sigma_um=sig, center_shift_um=shift)
    loss.backward()
    tag = f'{d}_V{v}'
    assert aux['feasible'] == bool(REF[f'{tag}_feasible'])
    np.testing.assert_allclose(float(loss.detach()), float(REF[f'{tag}_loss']), rtol=1e-10, atol=1e-12)
    for k in ('R_per_s', 'T_w_ns', 'V_ceiling', 'V_inf', 'eta_mean', 'e2_mean', 'C_mean', 'kept'):
        np.testing.assert_allclose(aux[k], float(REF[f'{tag}_{k}']), rtol=1e-9, atol=1e-12, err_msg=k)
    for g, k in ((C.grad, 'dC'), (sig.grad, 'dsigma'), (shift.grad, 'dshift')):
        np.testing.assert_allclose(g.numpy(), REF[f'{tag}_{k}'], rtol=1e-7, atol=1e-9 * np.abs(REF[f'{tag}_{k}']).max())
    np.testing.assert_allclose(float(beta.grad), float(REF[f'{tag}_dbeta']), rtol=1e-7)
    np.testing.assert_allclose(float(kappa.grad), float(REF[f'{tag}_dkappa']), rtol=1e-7)


def test_v5_rate():
    """Under the v5 objective (80-ps pulse), 'opt' gives 13.89 k/s at Vbar >= 0.99; the seed cannot reach 0.99 (ceiling
    0.983)."""
    for d, R_kps, Vc in (('opt', 13.89, 0.9921), ('seed', 0.0, 0.9832)):
        C, coords, beta, kappa, sig, shift = _inputs(d)
        with torch.no_grad():
            _, _, aux = ObjectiveV5(dict(PARAMS, V_target=0.99))(C, coords, beta, kappa, sig, shift)
        assert round(aux['R_per_s'] / 1e3, 2) == R_kps
        assert round(aux['V_ceiling'], 4) == Vc


def test_window_gradient_matches_finite_difference():
    """d(loss)/d(kappa) passes through the implicitly differentiated window T_w*."""
    C, coords, beta, kappa, sig, shift = _inputs('opt')
    obj = ObjectiveV5(dict(PARAMS, V_target=0.98))
    loss, _, _ = obj(C, coords, beta, kappa, sig, shift)
    loss.backward()
    h = 1e-5 * float(kappa.detach())
    with torch.no_grad():
        lp = float(obj(C, coords, beta, kappa + h, sig, shift)[0])
        lm = float(obj(C, coords, beta, kappa - h, sig, shift)[0])
    assert abs((lp - lm) / (2 * h) / float(kappa.grad) - 1) < 1e-3


def test_thermal_widths():
    """100 uK in the 1-mW trap (149.96, 200.93, 600.84 kHz): (103.8, 77.5, 26.0) nm rms."""
    s = [sigma_nm(100.0, f) for f in (149.96, 200.93, 600.84)]
    assert [round(v, 1) for v in s] == [103.8, 77.5, 26.0]


def test_p2_table():
    p2 = P2Table()
    x = torch.tensor([0.003, 0.1, 1.0], dtype=torch.float64)
    np.testing.assert_allclose(p2(x).numpy(), [0.0006511472876020719, 0.020441451590908044, 0.12047268838919534],
                               rtol=1e-12)
    assert math.isclose(p2.hf_leak(100.0), 6.309199316309275e-05, rel_tol=1e-12)


def test_unsupported_modes_rejected():
    with pytest.raises(ValueError):
        ObjectiveV5(dict(PARAMS, bin_mode='legacy'))
    with pytest.raises(ValueError):
        ObjectiveV5(dict(PARAMS, two_pole=False))
