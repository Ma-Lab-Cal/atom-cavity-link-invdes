"""The flipped objective: visibility at a fixed pair rate (R_floor), on the stored inputs of the uncut cavity ('seed')
and of an earlier optimized design ('opt') under the earlier v5 objective (CPU)."""
import os

import numpy as np
import pytest
import torch

from atomcavity.objective import ObjectiveV5

REF = np.load(os.path.join(os.path.dirname(__file__), 'data', 'objective_ref.npz'))
PARAMS = dict(T_uK=100.0, T_att_us=5.0, t_p_ps=80.0, T_w_max_ns=30.0, f_x_kHz=149.96, f_y_kHz=200.93,
              f_z_kHz=600.84, z0_nm=204.0, eta_fib=0.99, n_sobol_log2=15, V_target=0.99)


def _inputs(pre):
    return (torch.tensor(REF[f'{pre}_C']), [torch.tensor(REF[f'{pre}_coord{i}']) for i in range(3)],
            float(REF[f'{pre}_beta']), float(REF[f'{pre}_kappa']),
            dict(sigma_um=torch.tensor(REF[f'{pre}_sigma_um']),
                 center_shift_um=torch.tensor(REF[f'{pre}_center_shift_um'])))


def test_the_two_objectives_are_inverse_to_each_other():
    """'opt' gives 13.89 k/s at V 0.99, so at a floor of that rate its visibility is 0.99, in the same window."""
    C, co, b, k, kw = _inputs('opt')
    _, R, a_rate = ObjectiveV5(PARAMS)(C, co, b, k, **kw)
    loss, R2, a_vis = ObjectiveV5(dict(PARAMS, R_floor=float(R)))(C, co, b, k, **kw)
    assert a_vis['feasible'] and a_vis['V_at_Tw'] == pytest.approx(0.99, abs=1e-9)
    assert a_vis['T_w_ns'] == pytest.approx(a_rate['T_w_ns'], rel=1e-7)
    assert float(R2) == pytest.approx(float(R), rel=1e-9)
    assert float(loss) == pytest.approx(np.log(0.01), abs=1e-6)


def test_seed_and_opt_at_10k():
    obj = ObjectiveV5(dict(PARAMS, R_floor=1e4))
    a_seed = obj(*_inputs('seed')[:4], **_inputs('seed')[4])[2]
    a_opt = obj(*_inputs('opt')[:4], **_inputs('opt')[4])[2]
    assert a_seed['R_per_s'] == pytest.approx(1e4, rel=1e-9) and a_opt['R_per_s'] == pytest.approx(1e4, rel=1e-9)
    assert a_seed['V_at_Tw'] == pytest.approx(0.98320, abs=1e-5)
    assert a_opt['V_at_Tw'] == pytest.approx(0.99118, abs=1e-5)
    # the floor above the full-window rate is infeasible, with a loss that pushes that rate up
    loss, _, a = ObjectiveV5(dict(PARAMS, R_floor=1e5))(*_inputs('opt')[:4], **_inputs('opt')[4])
    assert not a['feasible'] and float(loss) == pytest.approx(20 + 10 * np.log(1e5 / a['R_inf']), rel=1e-9)


@pytest.mark.parametrize('pre', ['seed', 'opt'])
def test_gradient_matches_finite_differences(pre):
    """d loss / d(beta, kappa, C along a random direction): the implicit window derivative included."""
    C, co, b, k, kw = _inputs(pre)
    obj = ObjectiveV5(dict(PARAMS, R_floor=1e4))
    Ct = C.clone().requires_grad_(True)
    bt = torch.tensor(b, dtype=torch.float64, requires_grad=True)
    kt = torch.tensor(k, dtype=torch.float64, requires_grad=True)
    loss = obj(Ct, co, bt, kt, **kw)[0]
    loss.backward()
    d = torch.randn(C.shape, generator=torch.Generator().manual_seed(3), dtype=torch.float64) * C
    L = lambda dC=0.0, db=0.0, dk=0.0: float(obj(C + dC, co, b + db, k * (1 + dk), **kw)[0])
    for name, ad, fd in (
            ('beta', float(bt.grad) * 1e-4, (L(db=1e-4) - L(db=-1e-4)) / 2),
            ('kappa', float(kt.grad) * k * 1e-4, (L(dk=1e-4) - L(dk=-1e-4)) / 2),
            ('C', float((Ct.grad * d).sum()) * 1e-4, (L(dC=1e-4 * d) - L(dC=-1e-4 * d)) / 2)):
        assert ad == pytest.approx(fd, rel=2e-3, abs=1e-9), name

