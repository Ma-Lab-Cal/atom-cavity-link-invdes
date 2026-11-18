"""The tweezer permittivity map, and the tweezer solve + cloud against the code that produced the paper.

The solver test needs the fdtdx fork (skipped otherwise) and runs two small forward solves on the CPU (~1 min).
Its reference numbers were computed with the original implementation on the same inputs.
"""
import numpy as np
import pytest
import torch

from atomcavity.tweezer import TweezerCloud

NX, NY, NZ, DX, DZ = 21, 31, 100, 0.032, 0.010
IX0 = 9
Z_TW = (np.arange(NZ) - 0.5 * (NZ - 1)) * DZ


def _cavity_quarter():
    """A small quarter-domain permittivity: slab in z cells 0-2, beam half-width 7 cells, three elliptical holes."""
    eps = np.ones((40, 12, 6), np.float32)
    eps[:, :7, :3] = 3.99
    for xc in (8, 18, 28):
        for i in range(40):
            for j in range(12):
                if ((i - xc) / 3.2) ** 2 + (j / 2.6) ** 2 < 1:
                    eps[i, j, :3] = 1.0
    eps[:, 6, :3] = 2.5
    return torch.tensor(eps, requires_grad=True)


def test_build_eps_fine():
    eps_q = _cavity_quarter()
    e = TweezerCloud.build_eps_fine(eps_q, IX0, IX0 + NX, NY, Z_TW, 0.15, DZ)
    assert tuple(e.shape) == (NX, NY, NZ)
    # mirrored across y = 0 into 24 cells, then padded with air to 31 (3 below, 4 above)
    ef = e.detach()
    assert torch.equal(ef[:, 3:15], torch.flip(ef[:, 15:27], dims=[1]))
    assert torch.all(ef[:, :3] == 1.0) and torch.all(ef[:, 27:] == 1.0)
    # sub-cell slab fill: |z| <= 75 nm on a 10-nm grid centred on cell boundaries +-5 nm
    f = TweezerCloud.slab_fraction(Z_TW, 0.15, DZ)
    assert f.sum() == pytest.approx(15.0) and f.max() == 1.0 and f.min() == 0.0
    np.testing.assert_allclose(ef[0, 15].numpy(), 1.0 + (float(eps_q[IX0, 0, 0]) - 1.0) * f, rtol=1e-6)
    e.sum().backward()
    assert eps_q.grad[IX0:IX0 + NX, :, 0].abs().sum() > 0 and eps_q.grad[:, :, 1:].abs().sum() == 0


def test_cloud_matches_reference():
    pytest.importorskip('jax')
    pytest.importorskip('fdtdx')
    from atomcavity.tweezer import TweezerSolver
    try:
        solver = TweezerSolver((NX, NY, NZ), DX, DX, DZ, npml=6, npml_z=10, nt=3000, w0_um=0.9, dtype='float32',
                               backend='cpu')
    except RuntimeError as exc:                         # not the fork
        pytest.skip(str(exc))
    assert solver.nt == 3000
    cloud = TweezerCloud(solver, T_uK=100.0, depth_uK=1686.9)
    cloud.set_z(Z_TW)
    with torch.no_grad():
        eps_tw = TweezerCloud.build_eps_fine(_cavity_quarter(), IX0, IX0 + NX, NY, Z_TW, 0.15, DZ)
        alpha = cloud.calibrate(eps_tw)
        cen, sig, info = cloud.cloud_params(eps_tw, DX, DX, DZ, Z_TW)
    np.testing.assert_allclose(alpha, 8.939297647788562, rtol=1e-4)
    assert info['k0'] == 78
    np.testing.assert_allclose(float(cen[2]), 0.2835052013397217, rtol=1e-4)
    np.testing.assert_allclose([float(s) for s in sig], [0.2456037551164627, 0.06704138219356537,
                                                          0.025745125487446785], rtol=1e-4)
    np.testing.assert_allclose(info['depth_uK'], 1685.596923828125, rtol=1e-4)
